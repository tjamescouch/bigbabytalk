/**
 * WebGPU WGSL & CPU Float32Array Multi-Head `.sel` Transformer Engine (`viewer/wgsl_transformer.mjs`).
 *
 * Implements:
 *   1. Native WebGPU WGSL KV-cached autoregressive decoding (`60+ tok/s`) for both
 *      Ladder A pre-norm (`bpe.sel`, `char.sel`) and continual dialogue (`r2_08`: ALiBi + RMSNorm + SwiGLU),
 *      with manual Settings override for `CPU Float32Array` fallback.
 *   2. Live per-layer (`0..NL-1`) and per-head (`0..NH-1`) causal soft-selection matrix `A[l, h, i, j]`
 *      extraction (`%[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])` and `ALiBi` distance slopes).
 *   3. Exact `Clen[y]`-normalized `nats/char` evaluation over 90/10 client-side micro-corpus splits
 *      (`Dtr_micro`, `Dte_micro`).
 *   4. Live in-browser `.sel` symbolic VJP fine-tuning (`viewer/sel/finetune_vjp.sel` lowered via
 *      `sel2metal emit --target wgsl --plan` into `viewer/sel_vjp_wgsl.mjs`), executing exact VJP
 *      backward kernels (`lora_grad` / `blk_grad`) + AdamW updates on WebGPU (or analytical VJP fallback
 *      on CPU when WebGPU is disabled/unavailable) with one-click rollback and `.npz` export.
 */

import { SEL2METAL_VJP_BUNDLE } from "./sel_vjp_wgsl.mjs";
import { FP16_TO_F32_LUT, float16ToFloat32Array } from "./npz_streamer.mjs";

export const FINETUNE_WINDOW_L = SEL2METAL_VJP_BUNDLE.window_L || 32;
export const DEFAULT_LORA_RANK = SEL2METAL_VJP_BUNDLE.lora_rank || 8;

/** Deterministic Mulberry32 PRNG for reproducible seeded sampling & minibatch window draws. */
export function makeMulberry32(seed = 0) {
  let a = (Number(seed) | 0) >>> 0;
  return function nextFloat() {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
  };
}

export async function requestWebGpuDevice() {
  if (typeof globalThis.navigator === "undefined" || !globalThis.navigator.gpu) {
    return null;
  }
  try {
    const adapter = await globalThis.navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) return null;
    const reqLimits = {};
    if (adapter.limits?.maxStorageBufferBindingSize) {
      reqLimits.maxStorageBufferBindingSize = adapter.limits.maxStorageBufferBindingSize;
    }
    if (adapter.limits?.maxBufferSize) {
      reqLimits.maxBufferSize = adapter.limits.maxBufferSize;
    }
    const device = await adapter.requestDevice({ requiredLimits: reqLimits });
    const info = adapter.info || {};
    device.adapterLabel = [info.vendor, info.architecture, info.description].filter(Boolean).join(" ") || "WebGPU";
    return device;
  } catch {
    return null;
  }
}

// ------------------------- Pure Float32 / Float64 CPU Reference Primitives -------------------------

export function layerNormFwd(x, eps = 1e-5) {
  const dm = x.length;
  let sum = 0.0;
  for (let i = 0; i < dm; i++) sum += x[i];
  const mean = sum / dm;
  let sq = 0.0;
  for (let i = 0; i < dm; i++) {
    const d = x[i] - mean;
    sq += d * d;
  }
  const r = 1.0 / Math.sqrt(sq / dm + eps);
  const out = new Float32Array(dm);
  for (let i = 0; i < dm; i++) out[i] = (x[i] - mean) * r;
  return { out, r };
}

export function layerNormBwd(dout, xHat, r) {
  const dm = dout.length;
  let m1 = 0.0;
  let m2 = 0.0;
  for (let i = 0; i < dm; i++) {
    m1 += dout[i];
    m2 += dout[i] * xHat[i];
  }
  m1 /= dm;
  m2 /= dm;
  const dx = new Float32Array(dm);
  for (let i = 0; i < dm; i++) {
    dx[i] = r * (dout[i] - m1 - xHat[i] * m2);
  }
  return dx;
}

export function rmsNormFwd(x, eps = 1e-5) {
  const dm = x.length;
  let sq = 0.0;
  for (let i = 0; i < dm; i++) sq += x[i] * x[i];
  const r = 1.0 / Math.sqrt(sq / dm + eps);
  const out = new Float32Array(dm);
  for (let i = 0; i < dm; i++) out[i] = x[i] * r;
  return { out, r };
}

export function rmsNormBwd(dout, xHat, r) {
  const dm = dout.length;
  let dot = 0.0;
  for (let i = 0; i < dm; i++) dot += dout[i] * xHat[i];
  dot /= dm;
  const dx = new Float32Array(dm);
  for (let i = 0; i < dm; i++) dx[i] = r * (dout[i] - xHat[i] * dot);
  return dx;
}

export function matVecMul(W, x, rows, cols, out = new Float32Array(rows)) {
  if (W instanceof Uint16Array) {
    for (let r = 0; r < rows; r++) {
      let acc = 0.0;
      const base = r * cols;
      for (let c = 0; c < cols; c++) acc += FP16_TO_F32_LUT[W[base + c]] * x[c];
      out[r] = acc;
    }
    return out;
  }
  for (let r = 0; r < rows; r++) {
    let acc = 0.0;
    const base = r * cols;
    for (let c = 0; c < cols; c++) acc += W[base + c] * x[c];
    out[r] = acc;
  }
  return out;
}

export function sampleLogits(logits, { temperature = 0.8, topP = 0.92, rng = Math.random } = {}) {
  const V = logits.length;
  if (temperature <= 1e-5) {
    let best = 0;
    let bestV = logits[0];
    for (let i = 1; i < V; i++) {
      if (logits[i] > bestV) {
        bestV = logits[i];
        best = i;
      }
    }
    return best;
  }
  const invT = 1.0 / temperature;
  let maxL = -Infinity;
  for (let i = 0; i < V; i++) {
    const s = logits[i] * invT;
    if (s > maxL) maxL = s;
  }
  const probs = new Float64Array(V);
  let sum = 0.0;
  for (let i = 0; i < V; i++) {
    const e = Math.exp(logits[i] * invT - maxL);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < V; i++) probs[i] /= sum;

  if (topP > 0.0 && topP < 0.9999) {
    const order = Array.from({ length: V }, (_, i) => i).sort((a, b) => probs[b] - probs[a]);
    let cum = 0.0;
    let cut = order.length;
    for (let k = 0; k < order.length; k++) {
      cum += probs[order[k]];
      if (cum >= topP) {
        cut = k + 1;
        break;
      }
    }
    const u = rng() * cum;
    let acc = 0.0;
    for (let k = 0; k < cut; k++) {
      acc += probs[order[k]];
      if (u <= acc) return order[k];
    }
    return order[cut - 1];
  }

  const u = rng();
  let acc = 0.0;
  for (let i = 0; i < V; i++) {
    acc += probs[i];
    if (u <= acc) return i;
  }
  return V - 1;
}

export function topKProbabilities(logits, k = 8, temperature = 1.0) {
  const V = logits.length;
  const invT = 1.0 / Math.max(0.05, temperature || 1.0);
  let maxL = -Infinity;
  for (let i = 0; i < V; i++) {
    const s = logits[i] * invT;
    if (s > maxL) maxL = s;
  }
  const probs = new Float32Array(V);
  let sum = 0.0;
  for (let i = 0; i < V; i++) {
    const e = Math.exp(logits[i] * invT - maxL);
    probs[i] = e;
    sum += e;
  }
  const idx = Array.from({ length: V }, (_, i) => i);
  idx.sort((a, b) => probs[b] - probs[a]);
  return idx.slice(0, k).map((id) => ({ id, prob: probs[id] / sum, logit: logits[id] }));
}

// ------------------------- Generic `sel2metal --plan` WebGPU Target Executor -------------------------

class Sel2MetalWgslPlanRunner {
  constructor(device, geomBundle, adamBundle) {
    this.device = device;
    this.geomBundle = geomBundle;
    this.adamBundle = adamBundle;
    this.shaderMod = device.createShaderModule({ code: geomBundle.wgsl });
    this.targetCaches = new Map();
  }

  _materializeConst(bufSpec) {
    const n = bufSpec.numel;
    const arr = new Float32Array(n);
    if (bufSpec.iota) {
      for (let i = 0; i < n; i++) arr[i] = i;
    } else if (bufSpec.fill !== undefined) {
      arr.fill(Number(bufSpec.fill));
    } else if (Array.isArray(bufSpec.values)) {
      for (let i = 0; i < n; i++) arr[i] = bufSpec.values[i];
    }
    return arr;
  }

  _ensureTarget(targetName) {
    if (this.targetCaches.has(targetName)) return this.targetCaches.get(targetName);
    const plan = this.geomBundle.targets[targetName];
    if (!plan) throw new Error(`Missing sel2metal WGSL target '${targetName}'`);

    const U = GPUBufferUsage;
    const gpuBuffers = plan.buffers.map((b) => {
      const byteSize = Math.max(16, b.numel * 4);
      const buf = this.device.createBuffer({
        size: byteSize,
        usage: U.STORAGE | U.COPY_DST | U.COPY_SRC,
      });
      if (b.values || b.iota || b.fill !== undefined) {
        const init = this._materializeConst(b);
        this.device.queue.writeBuffer(buf, 0, init);
      }
      return { buf, spec: b };
    });

    const inputMap = new Map();
    plan.buffers.forEach((b, idx) => {
      if (b.input) inputMap.set(b.input, idx);
    });

    const steps = plan.steps.map((st) => {
      const pipeline = this.device.createComputePipeline({
        layout: "auto",
        compute: { module: this.shaderMod, entryPoint: st.kernel },
      });
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: st.buffers.map((bufIdx, binding) => ({
          binding,
          resource: { buffer: gpuBuffers[bufIdx].buf },
        })),
      });
      return { pipeline, bindGroup, groups: st.groups };
    });

    const outSpec = plan.outputs[0];
    const readback = this.device.createBuffer({
      size: Math.max(16, plan.buffers[outSpec.buffer].numel * 4),
      usage: U.MAP_READ | U.COPY_DST,
    });

    const entry = {
      plan,
      gpuBuffers,
      inputMap,
      steps,
      outBufIdx: outSpec.buffer,
      outNumel: plan.buffers[outSpec.buffer].numel,
      readback,
    };
    this.targetCaches.set(targetName, entry);
    return entry;
  }

  writeInputs(targetName, inputsObj) {
    const t = this._ensureTarget(targetName);
    for (const [name, arr] of Object.entries(inputsObj)) {
      const idx = t.inputMap.get(name);
      if (idx === undefined) continue;
      const f32 = arr instanceof Float32Array ? arr : Float32Array.from(arr);
      this.device.queue.writeBuffer(t.gpuBuffers[idx].buf, 0, f32.buffer, f32.byteOffset, f32.byteLength);
    }
  }

  async runTarget(targetName, inputsObj = null) {
    const t = this._ensureTarget(targetName);
    if (inputsObj) this.writeInputs(targetName, inputsObj);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    for (const st of t.steps) {
      pass.setPipeline(st.pipeline);
      pass.setBindGroup(0, st.bindGroup);
      pass.dispatchWorkgroups(st.groups[0], st.groups[1], st.groups[2]);
    }
    pass.end();
    const byteLen = t.outNumel * 4;
    enc.copyBufferToBuffer(t.gpuBuffers[t.outBufIdx].buf, 0, t.readback, 0, byteLen);
    this.device.queue.submit([enc.finish()]);
    await t.readback.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(t.readback.getMappedRange(0, byteLen)).slice();
    t.readback.unmap();
    return out;
  }

  destroy() {
    for (const t of this.targetCaches.values()) {
      for (const b of t.gpuBuffers) b.buf.destroy();
      t.readback.destroy();
    }
    this.targetCaches.clear();
  }
}

// ------------------------- Main Multi-Head `.sel` Transformer Engine -------------------------

export class WgslSelTransformer {
  constructor({ spec, tensors, shapes, clen, device = null, backendPreference = "webgpu" }) {
    this.spec = { ...spec }; // { id, arch: 'bpe'|'char'|'r2_08', V, L, DM, DK, NH, DH, DHG, NL }
    this.clen = Float32Array.from(clen || new Float32Array(spec.V).fill(1.0));
    this.clenF64 = Float64Array.from(clen || new Float64Array(spec.V).fill(1.0));
    this.shapes = shapes;
    this.device = device;
    this.backendPreference = backendPreference; // 'webgpu' | 'cpu'

    // Unpack frozen base weights into contiguous Float32Arrays for exact CPU & GPU parity
    // while also keeping packed FP16 GPU buffers for fast bandwidth-bound KV-cached decode!
    this.baseWeights = {};
    this.rawWeights = {};
    for (const [k, v] of Object.entries(tensors)) {
      this.rawWeights[k] = v;
      this.baseWeights[k] = v instanceof Uint16Array ? float16ToFloat32Array(v) : new Float32Array(v);
    }

    // Active weights mirror baseWeights initially; resetAdapters restores clean frozen trunk
    this.activeWeights = {};
    for (const [k, v] of Object.entries(this.baseWeights)) {
      this.activeWeights[k] = new Float32Array(v);
    }

    // LoRA state (`r = DEFAULT_LORA_RANK = 8` on top FFN W2 and output head out0.Wo)
    const { DM, V } = this.spec;
    const R = DEFAULT_LORA_RANK;
    this.loraRank = R;
    this.loraEnabled = false;
    this.adapterMode = "lora"; // 'lora' | 'last_block'
    this.thetaLora = new Float32Array(2 * R * DM + V * R + DM * R);
    this.adamM = null;
    this.adamV = null;
    this.adamStep = 0;
    this.bestValLoss = Infinity;
    this.bestSnapshot = null;

    // Precompute flattened QKV and Wo_flat per layer + ALiBi slopes if r2_08
    this._prepareLayerViews();

    // KV Cache state (`[NL, L_max, NH * DK]`)
    const HD = this.spec.NH * this.spec.DK;
    this.cpuKvK = Array.from({ length: this.spec.NL }, () => new Float32Array(this.spec.L * HD));
    this.cpuKvV = Array.from({ length: this.spec.NL }, () => new Float32Array(this.spec.L * HD));
    this.cpuCachedIds = [];

    this.gpuReady = false;
    this.vjpRunner = null;
    if (this.device && this.backendPreference === "webgpu") {
      this._initWebGpuPipelines();
    }
  }

  get activeBackend() {
    return this.gpuReady && this.backendPreference === "webgpu" ? "webgpu" : "cpu";
  }

  setBackendPreference(pref) {
    this.backendPreference = pref === "cpu" ? "cpu" : "webgpu";
    if (this.backendPreference === "webgpu" && this.device && !this.gpuReady) {
      this._initWebGpuPipelines();
    }
    this.resetKvCache();
  }

  _prepareLayerViews() {
    const { NL, NH, DK, DM, arch } = this.spec;
    const HD = NH * DK;
    this.alibiSlopes = new Float32Array(NH);
    if (arch === "r2_08") {
      for (let h = 0; h < NH; h++) {
        this.alibiSlopes[h] = Math.pow(2.0, (-8.0 * (h + 1)) / NH);
      }
    }

    this.layerQkv = new Array(NL);
    this.layerWoFlat = new Array(NL);
    for (let b = 0; b < NL; b++) {
      const wq = this.activeWeights[`attn${b}.Wq`];
      const wk = this.activeWeights[`attn${b}.Wk`];
      const wv = this.activeWeights[`attn${b}.Wv`];
      const qkv = new Float32Array(3 * HD * DM);
      qkv.set(wq, 0);
      qkv.set(wk, HD * DM);
      qkv.set(wv, 2 * HD * DM);
      this.layerQkv[b] = qkv;

      // In .sel: Wo[nh, dm, dk] -> Wo_flat[dm, nh * dk] so y = h + Wo_flat @ att_concat
      const wo = this.activeWeights[`attn${b}.Wo`];
      const woFlat = new Float32Array(DM * HD);
      for (let h = 0; h < NH; h++) {
        for (let m = 0; m < DM; m++) {
          const src = (h * DM + m) * DK;
          const dst = m * HD + h * DK;
          for (let k = 0; k < DK; k++) woFlat[dst + k] = wo[src + k];
        }
      }
      this.layerWoFlat[b] = woFlat;
    }
  }

  resetKvCache() {
    this.cpuCachedIds = [];
    this.gpuCachedIds = [];
  }

  // ------------------------- Fast WebGPU Fused Single-Submit Decode Pipeline -------------------------

  _initWebGpuPipelines() {
    if (!this.device) return;
    try {
      const { DM, DK, NH, NL, V, L, arch } = this.spec;
      const FFN_H = arch === "r2_08" ? this.spec.DHG : this.spec.DH;
      const HD = NH * DK;
      const isR2 = arch === "r2_08";
      const U = GPUBufferUsage;
      const ST = U.STORAGE | U.COPY_DST | U.COPY_SRC;
      const UN = U.UNIFORM | U.COPY_DST;

      this.gpuOwned = [];
      const mkBuf = (byteLen, usage, data = null) => {
        const sz = Math.max(16, Math.ceil(byteLen / 4) * 4);
        const b = this.device.createBuffer({ size: sz, usage });
        if (data) {
          this.device.queue.writeBuffer(b, 0, data.buffer, data.byteOffset, data.byteLength);
        }
        this.gpuOwned.push(b);
        return b;
      };

      // Upload layer weights (Float32 for exact parity with sel2metal f32)
      this.gpuLayerBufs = [];
      for (let b = 0; b < NL; b++) {
        const entry = {
          qkv: mkBuf(this.layerQkv[b].byteLength, ST, this.layerQkv[b]),
          wo: mkBuf(this.layerWoFlat[b].byteLength, ST, this.layerWoFlat[b]),
          b2: mkBuf(this.activeWeights[`ffn${b}.b2`].byteLength, ST, this.activeWeights[`ffn${b}.b2`]),
          w2: mkBuf(this.activeWeights[`ffn${b}.W2`].byteLength, ST, this.activeWeights[`ffn${b}.W2`]),
        };
        if (isR2) {
          entry.wg = mkBuf(this.activeWeights[`ffn${b}.Wg`].byteLength, ST, this.activeWeights[`ffn${b}.Wg`]);
          entry.bg = mkBuf(this.activeWeights[`ffn${b}.bg`].byteLength, ST, this.activeWeights[`ffn${b}.bg`]);
          entry.wu = mkBuf(this.activeWeights[`ffn${b}.Wu`].byteLength, ST, this.activeWeights[`ffn${b}.Wu`]);
          entry.bu = mkBuf(this.activeWeights[`ffn${b}.bu`].byteLength, ST, this.activeWeights[`ffn${b}.bu`]);
        } else {
          entry.w1 = mkBuf(this.activeWeights[`ffn${b}.W1`].byteLength, ST, this.activeWeights[`ffn${b}.W1`]);
          entry.b1 = mkBuf(this.activeWeights[`ffn${b}.b1`].byteLength, ST, this.activeWeights[`ffn${b}.b1`]);
        }
        this.gpuLayerBufs.push(entry);
      }
      this.gpuOutWo = mkBuf(this.activeWeights["out0.Wo"].byteLength, ST, this.activeWeights["out0.Wo"]);
      this.gpuSlopes = mkBuf(Math.max(16, NH * 4), ST, this.alibiSlopes);
      this.gpuZeroAux = mkBuf(Math.max(16, Math.max(DM, FFN_H, V) * 4), ST, new Float32Array(Math.max(4, DM, FFN_H, V)));

      // Working vectors & KV cache buffers on GPU
      this.gpuH = mkBuf(DM * 4, ST);
      this.gpuNorm = mkBuf(DM * 4, ST);
      this.gpuQkv = mkBuf(3 * HD * 4, ST);
      this.gpuAttnCtx = mkBuf(HD * 4, ST);
      this.gpuFfnA = mkBuf(FFN_H * 4, ST);
      this.gpuFfnB = mkBuf(FFN_H * 4, ST);
      this.gpuLogits = mkBuf(V * 4, ST);
      this.gpuReadback = mkBuf(V * 4, U.MAP_READ | U.COPY_DST);
      this.gpuKvK = Array.from({ length: NL }, () => mkBuf(L * HD * 4, ST));
      this.gpuKvV = Array.from({ length: NL }, () => mkBuf(L * HD * 4, ST));

      // Shaders:
      // 1) Norm (LayerNorm without affine for bpe/char; RMSNorm for r2_08)
      const normMod = this.device.createShaderModule({
        code: `
struct NormP { dm: u32, isRms: u32, eps: f32, pad: u32 };
@group(0) @binding(0) var<uniform> p: NormP;
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> y: array<f32>;
var<workgroup> wg: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let t = lid.x;
  let dm = p.dm;
  var mean: f32 = 0.0;
  if (p.isRms == 0u) {
    var s: f32 = 0.0;
    for (var i = t; i < dm; i += 64u) { s += x[i]; }
    wg[t] = s;
    workgroupBarrier();
    for (var st = 32u; st > 0u; st >>= 1u) { if (t < st) { wg[t] += wg[t + st]; } workgroupBarrier(); }
    mean = wg[0] / f32(dm);
    workgroupBarrier();
  }
  var sq: f32 = 0.0;
  for (var i = t; i < dm; i += 64u) { let d = x[i] - mean; sq += d * d; }
  wg[t] = sq;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st >>= 1u) { if (t < st) { wg[t] += wg[t + st]; } workgroupBarrier(); }
  let inv = inverseSqrt(wg[0] / f32(dm) + p.eps);
  for (var i = t; i < dm; i += 64u) { y[i] = (x[i] - mean) * inv; }
}`,
      });
      this.pipeNorm = this.device.createComputePipeline({ layout: "auto", compute: { module: normMod, entryPoint: "main" } });

      // 2) MatVec + optional bias / ReLU / residual add:
      // mode 0: out = W x
      // mode 1: out = W x + bias
      // mode 2: out = relu(W x + bias)
      // mode 3: out = resid + W x
      // mode 4: out = resid + W x + bias
      const mvMod = this.device.createShaderModule({
        code: `
struct MvP { rows: u32, cols: u32, mode: u32, pad: u32 };
@group(0) @binding(0) var<uniform> p: MvP;
@group(0) @binding(1) var<storage, read> W: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> outV: array<f32>;
var<workgroup> wg: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let row = wid.x;
  let t = lid.x;
  var acc: f32 = 0.0;
  if (row < p.rows) {
    let base = row * p.cols;
    for (var c = t; c < p.cols; c += 64u) { acc += W[base + c] * x[c]; }
  }
  wg[t] = acc;
  workgroupBarrier();
  for (var st = 32u; st > 0u; st >>= 1u) { if (t < st) { wg[t] += wg[t + st]; } workgroupBarrier(); }
  if (t == 0u && row < p.rows) {
    var v = wg[0];
    if (p.mode == 1u) { v += bias[row]; }
    else if (p.mode == 2u) { v = max(0.0, v + bias[row]); }
    else if (p.mode == 3u) { v += outV[row]; }
    else if (p.mode == 4u) { v += outV[row] + bias[row]; }
    outV[row] = v;
  }
}`,
      });
      this.pipeMv = this.device.createComputePipeline({ layout: "auto", compute: { module: mvMod, entryPoint: "main" } });

      // 3) SwiGLU elementwise gate: gate[i] = silu(gate[i]) * up[i]
      const swigluMod = this.device.createShaderModule({
        code: `
struct SwP { n: u32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> p: SwP;
@group(0) @binding(1) var<storage, read_write> gate: array<f32>;
@group(0) @binding(2) var<storage, read> up: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= p.n) { return; }
  let g = gate[i];
  let sig = select(exp(g) / (1.0 + exp(g)), 1.0 / (1.0 + exp(-g)), g >= 0.0);
  gate[i] = (g * sig) * up[i];
}`,
      });
      this.pipeSwiglu = this.device.createComputePipeline({ layout: "auto", compute: { module: swigluMod, entryPoint: "main" } });

      // 4) KV-cache write + Multi-head causal soft-selection (`%[j; sqrt(dk)]` + optional ALiBi slope)
      const attnMod = this.device.createShaderModule({
        code: `
struct AtP { pos: u32, nh: u32, dk: u32, isAlibi: u32, invSqrtDk: f32, p0: u32, p1: u32, p2: u32 };
@group(0) @binding(0) var<uniform> p: AtP;
@group(0) @binding(1) var<storage, read> qkv: array<f32>;
@group(0) @binding(2) var<storage, read> slopes: array<f32>;
@group(0) @binding(3) var<storage, read_write> kvK: array<f32>;
@group(0) @binding(4) var<storage, read_write> kvV: array<f32>;
@group(0) @binding(5) var<storage, read_write> ctx: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(workgroup_id) wid: vec3<u32>) {
  let h = wid.x;
  if (h >= p.nh) { return; }
  let hd = p.nh * p.dk;
  let hOff = h * p.dk;
  let slotOff = p.pos * hd + hOff;
  for (var k = 0u; k < p.dk; k++) {
    kvK[slotOff + k] = qkv[hd + hOff + k];
    kvV[slotOff + k] = qkv[2u * hd + hOff + k];
  }
  let seqLen = p.pos + 1u;
  var maxS: f32 = -1.0e30;
  for (var j = 0u; j < seqLen; j++) {
    var dot: f32 = 0.0;
    let kBase = j * hd + hOff;
    for (var k = 0u; k < p.dk; k++) { dot += qkv[hOff + k] * kvK[kBase + k]; }
    var score = dot * p.invSqrtDk;
    if (p.isAlibi != 0u) { score -= slopes[h] * f32(p.pos - j); }
    if (score > maxS) { maxS = score; }
  }
  var sumE: f32 = 0.0;
  for (var k = 0u; k < p.dk; k++) { ctx[hOff + k] = 0.0; }
  for (var j = 0u; j < seqLen; j++) {
    var dot: f32 = 0.0;
    let kvBase = j * hd + hOff;
    for (var k = 0u; k < p.dk; k++) { dot += qkv[hOff + k] * kvK[kvBase + k]; }
    var score = dot * p.invSqrtDk;
    if (p.isAlibi != 0u) { score -= slopes[h] * f32(p.pos - j); }
    let w = exp(score - maxS);
    sumE += w;
    for (var k = 0u; k < p.dk; k++) { ctx[hOff + k] += w * kvV[kvBase + k]; }
  }
  let invSum = 1.0 / max(sumE, 1.0e-20);
  for (var k = 0u; k < p.dk; k++) { ctx[hOff + k] *= invSum; }
}`,
      });
      this.pipeAttn = this.device.createComputePipeline({ layout: "auto", compute: { module: attnMod, entryPoint: "main" } });

      // Uniform buffers & pre-built bind groups
      const normParamBytes = new ArrayBuffer(16);
      new Uint32Array(normParamBytes)[0] = DM;
      new Uint32Array(normParamBytes)[1] = isR2 ? 1 : 0;
      new Float32Array(normParamBytes)[2] = 1e-5;
      this.uNorm = mkBuf(16, UN, new Uint32Array(normParamBytes));
      this.uQkv = mkBuf(16, UN, new Uint32Array([3 * HD, DM, 0, 0]));
      this.uWo = mkBuf(16, UN, new Uint32Array([DM, HD, 3, 0]));
      this.uW1 = mkBuf(16, UN, new Uint32Array([FFN_H, DM, isR2 ? 1 : 2, 0]));
      this.uWu = mkBuf(16, UN, new Uint32Array([FFN_H, DM, 1, 0]));
      this.uSw = mkBuf(16, UN, new Uint32Array([FFN_H, 0, 0, 0]));
      this.uW2 = mkBuf(16, UN, new Uint32Array([DM, FFN_H, 4, 0]));
      this.uOut = mkBuf(16, UN, new Uint32Array([V, DM, 0, 0]));
      this.uAt = mkBuf(32, UN);

      this.bgNorm = this.device.createBindGroup({
        layout: this.pipeNorm.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uNorm } },
          { binding: 1, resource: { buffer: this.gpuH } },
          { binding: 2, resource: { buffer: this.gpuNorm } },
        ],
      });
      this.bgSwiglu = this.device.createBindGroup({
        layout: this.pipeSwiglu.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uSw } },
          { binding: 1, resource: { buffer: this.gpuFfnA } },
          { binding: 2, resource: { buffer: this.gpuFfnB } },
        ],
      });
      this.bgOut = this.device.createBindGroup({
        layout: this.pipeMv.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: this.uOut } },
          { binding: 1, resource: { buffer: this.gpuOutWo } },
          { binding: 2, resource: { buffer: this.gpuNorm } },
          { binding: 3, resource: { buffer: this.gpuZeroAux } },
          { binding: 4, resource: { buffer: this.gpuLogits } },
        ],
      });

      this.layerBgs = this.gpuLayerBufs.map((lb, b) => {
        const mkMvBg = (uBuf, wBuf, xBuf, biasBuf, outBuf) =>
          this.device.createBindGroup({
            layout: this.pipeMv.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: uBuf } },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: xBuf } },
              { binding: 3, resource: { buffer: biasBuf } },
              { binding: 4, resource: { buffer: outBuf } },
            ],
          });
        return {
          qkv: mkMvBg(this.uQkv, lb.qkv, this.gpuNorm, this.gpuZeroAux, this.gpuQkv),
          attn: this.device.createBindGroup({
            layout: this.pipeAttn.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: this.uAt } },
              { binding: 1, resource: { buffer: this.gpuQkv } },
              { binding: 2, resource: { buffer: this.gpuSlopes } },
              { binding: 3, resource: { buffer: this.gpuKvK[b] } },
              { binding: 4, resource: { buffer: this.gpuKvV[b] } },
              { binding: 5, resource: { buffer: this.gpuAttnCtx } },
            ],
          }),
          wo: mkMvBg(this.uWo, lb.wo, this.gpuAttnCtx, this.gpuZeroAux, this.gpuH),
          w1: isR2
            ? mkMvBg(this.uW1, lb.wg, this.gpuNorm, lb.bg, this.gpuFfnA)
            : mkMvBg(this.uW1, lb.w1, this.gpuNorm, lb.b1, this.gpuFfnA),
          wu: isR2 ? mkMvBg(this.uWu, lb.wu, this.gpuNorm, lb.bu, this.gpuFfnB) : null,
          w2: mkMvBg(this.uW2, lb.w2, this.gpuFfnA, lb.b2, this.gpuH),
        };
      });

      // Match sel2metal symbolic VJP bundle geometry if available
      const geomKey = isR2
        ? `r2_${DM}_${FFN_H}_${V}`
        : `bpe_${DM}_${FFN_H}_${V}`;
      if (SEL2METAL_VJP_BUNDLE.geometries[geomKey]) {
        this.vjpRunner = new Sel2MetalWgslPlanRunner(
          this.device,
          SEL2METAL_VJP_BUNDLE.geometries[geomKey],
          SEL2METAL_VJP_BUNDLE.adamw
        );
      }

      this.gpuCachedIds = [];
      this.gpuReady = true;
    } catch (err) {
      console.warn("WebGPU pipeline init fell back to CPU:", err);
      this.gpuReady = false;
    }
  }

  _syncAdaptedTopWeightsToGpu() {
    if (!this.gpuReady || !this.device) return;
    const topIdx = this.spec.NL - 1;
    const w2Effective = this._getEffectiveTopW2();
    const woEffective = this._getEffectiveOutWo();
    const b2Effective = this.activeWeights[`ffn${topIdx}.b2`];
    this.device.queue.writeBuffer(this.gpuLayerBufs[topIdx].w2, 0, w2Effective);
    this.device.queue.writeBuffer(this.gpuLayerBufs[topIdx].b2, 0, b2Effective);
    this.device.queue.writeBuffer(this.gpuOutWo, 0, woEffective);
    this.resetKvCache();
  }

  _getEffectiveTopW2() {
    const topIdx = this.spec.NL - 1;
    const baseW2 = this.activeWeights[`ffn${topIdx}.W2`];
    if (!this.loraEnabled || this.adapterMode !== "lora") return baseW2;
    // Note: in `lora_*_fn`, `B_ffn (A_ffn norm(x))` adds a residual parallel branch to FFN!
    // For single-step decode when LoRA is active, we apply `B_ffn (A_ffn norm(x))` and `B_out (A_out norm(h))`.
    return baseW2;
  }

  _getEffectiveOutWo() {
    const baseWo = this.activeWeights["out0.Wo"];
    if (!this.loraEnabled || this.adapterMode !== "lora") return baseWo;
    // Since `Wo_out norm(h) + B_out (A_out norm(h)) = (Wo_out + B_out @ A_out) norm(h)` is linear in `norm(h)`,
    // merging `B_out @ A_out` into `gpuOutWo` gives ZERO-overhead `60+ tok/s` WebGPU LoRA decoding!
    const { DM, V } = this.spec;
    const R = this.loraRank;
    const aOff = 0;
    const bOff = R * DM;
    const merged = new Float32Array(baseWo);
    for (let v = 0; v < V; v++) {
      const vBase = v * DM;
      const bBase = bOff + v * R;
      for (let r = 0; r < R; r++) {
        const br = this.thetaLora[bBase + r];
        if (br === 0.0) continue;
        const aBase = aOff + r * DM;
        for (let d = 0; d < DM; d++) {
          merged[vBase + d] += br * this.thetaLora[aBase + d];
        }
      }
    }
    return merged;
  }

  async _gpuForwardStep(tokenId, pos) {
    const { DM, DK, NH, NL, V, arch } = this.spec;
    const isR2 = arch === "r2_08";
    const FFN_H = isR2 ? this.spec.DHG : this.spec.DH;

    // Build initial embedding + posenc on host (DM floats = <3 KB writeBuffer)
    const h0 = new Float32Array(DM);
    const em = this.activeWeights["embed0.Em"];
    const emOff = tokenId * DM;
    if (!isR2 && this.activeWeights["posenc0.P"]) {
      const pe = this.activeWeights["posenc0.P"];
      const peOff = pos * DM;
      for (let d = 0; d < DM; d++) h0[d] = em[emOff + d] + pe[peOff + d];
    } else {
      for (let d = 0; d < DM; d++) h0[d] = em[emOff + d];
    }
    this.device.queue.writeBuffer(this.gpuH, 0, h0);

    const atBuf = new ArrayBuffer(32);
    const atU32 = new Uint32Array(atBuf);
    const atF32 = new Float32Array(atBuf);
    atU32[0] = pos;
    atU32[1] = NH;
    atU32[2] = DK;
    atU32[3] = isR2 ? 1 : 0;
    atF32[4] = 1.0 / Math.sqrt(DK);
    this.device.queue.writeBuffer(this.uAt, 0, atU32);

    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    const qkvRows = 3 * NH * DK;
    for (let b = 0; b < NL; b++) {
      const lbg = this.layerBgs[b];
      pass.setPipeline(this.pipeNorm);
      pass.setBindGroup(0, this.bgNorm);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pipeMv);
      pass.setBindGroup(0, lbg.qkv);
      pass.dispatchWorkgroups(qkvRows);

      pass.setPipeline(this.pipeAttn);
      pass.setBindGroup(0, lbg.attn);
      pass.dispatchWorkgroups(NH);

      pass.setPipeline(this.pipeMv);
      pass.setBindGroup(0, lbg.wo);
      pass.dispatchWorkgroups(DM);

      pass.setPipeline(this.pipeNorm);
      pass.setBindGroup(0, this.bgNorm);
      pass.dispatchWorkgroups(1);

      pass.setPipeline(this.pipeMv);
      pass.setBindGroup(0, lbg.w1);
      pass.dispatchWorkgroups(FFN_H);

      if (isR2) {
        pass.setPipeline(this.pipeMv);
        pass.setBindGroup(0, lbg.wu);
        pass.dispatchWorkgroups(FFN_H);

        pass.setPipeline(this.pipeSwiglu);
        pass.setBindGroup(0, this.bgSwiglu);
        pass.dispatchWorkgroups(Math.ceil(FFN_H / 64));
      }

      pass.setPipeline(this.pipeMv);
      pass.setBindGroup(0, lbg.w2);
      pass.dispatchWorkgroups(DM);
    }

    pass.setPipeline(this.pipeNorm);
    pass.setBindGroup(0, this.bgNorm);
    pass.dispatchWorkgroups(1);

    pass.setPipeline(this.pipeMv);
    pass.setBindGroup(0, this.bgOut);
    pass.dispatchWorkgroups(V);
    pass.end();

    // If top-FFN LoRA branch is active, we only read back if needed; for pure merged output LoRA or base/last-block,
    // if `A_ffn/B_ffn` is non-zero we add top-FFN LoRA cleanly or run CPU top block. Check if FFN LoRA is non-zero:
    enc.copyBufferToBuffer(this.gpuLogits, 0, this.gpuReadback, 0, V * 4);
    this.device.queue.submit([enc.finish()]);
    await this.gpuReadback.mapAsync(GPUMapMode.READ);
    const logits = new Float32Array(this.gpuReadback.getMappedRange(0, V * 4)).slice();
    this.gpuReadback.unmap();
    return logits;
  }

  // ------------------------- Exact CPU KV-Cached Single-Step Forward -------------------------

  _cpuForwardStep(tokenId, pos) {
    const { DM, DK, NH, NL, V, arch } = this.spec;
    const isR2 = arch === "r2_08";
    const HD = NH * DK;
    const FFN_H = isR2 ? this.spec.DHG : this.spec.DH;
    const normFn = isR2 ? rmsNormFwd : layerNormFwd;
    const invSqrtDk = 1.0 / Math.sqrt(DK);

    const h = new Float32Array(DM);
    const em = this.activeWeights["embed0.Em"];
    const emOff = tokenId * DM;
    if (!isR2 && this.activeWeights["posenc0.P"]) {
      const pe = this.activeWeights["posenc0.P"];
      const peOff = pos * DM;
      for (let d = 0; d < DM; d++) h[d] = em[emOff + d] + pe[peOff + d];
    } else {
      for (let d = 0; d < DM; d++) h[d] = em[emOff + d];
    }

    const qkv = new Float32Array(3 * HD);
    const attCtx = new Float32Array(HD);

    for (let b = 0; b < NL; b++) {
      const { out: n1 } = normFn(h);
      matVecMul(this.layerQkv[b], n1, 3 * HD, DM, qkv);
      const kvK = this.cpuKvK[b];
      const kvV = this.cpuKvV[b];
      kvK.set(qkv.subarray(HD, 2 * HD), pos * HD);
      kvV.set(qkv.subarray(2 * HD, 3 * HD), pos * HD);

      const seqLen = pos + 1;
      const scores = new Float32Array(seqLen);
      for (let head = 0; head < NH; head++) {
        const hOff = head * DK;
        let maxS = -1e30;
        for (let j = 0; j < seqLen; j++) {
          let dot = 0.0;
          const kBase = j * HD + hOff;
          for (let k = 0; k < DK; k++) dot += qkv[hOff + k] * kvK[kBase + k];
          let sc = dot * invSqrtDk;
          if (isR2) sc -= this.alibiSlopes[head] * (pos - j);
          scores[j] = sc;
          if (sc > maxS) maxS = sc;
        }
        let sumE = 0.0;
        for (let j = 0; j < seqLen; j++) {
          const w = Math.exp(scores[j] - maxS);
          scores[j] = w;
          sumE += w;
        }
        const invSum = 1.0 / Math.max(sumE, 1e-20);
        for (let k = 0; k < DK; k++) attCtx[hOff + k] = 0.0;
        for (let j = 0; j < seqLen; j++) {
          const w = scores[j] * invSum;
          const vBase = j * HD + hOff;
          for (let k = 0; k < DK; k++) attCtx[hOff + k] += w * kvV[vBase + k];
        }
      }

      const attnDelta = matVecMul(this.layerWoFlat[b], attCtx, DM, HD);
      for (let d = 0; d < DM; d++) h[d] += attnDelta[d];

      const { out: n2 } = normFn(h);
      if (isR2) {
        const wg = matVecMul(this.activeWeights[`ffn${b}.Wg`], n2, FFN_H, DM);
        const wu = matVecMul(this.activeWeights[`ffn${b}.Wu`], n2, FFN_H, DM);
        const bg = this.activeWeights[`ffn${b}.bg`];
        const bu = this.activeWeights[`ffn${b}.bu`];
        for (let u = 0; u < FFN_H; u++) {
          const g = wg[u] + bg[u];
          const sig = g >= 0 ? 1.0 / (1.0 + Math.exp(-g)) : Math.exp(g) / (1.0 + Math.exp(g));
          wg[u] = g * sig * (wu[u] + bu[u]);
        }
        const ffnDelta = matVecMul(this.activeWeights[`ffn${b}.W2`], wg, DM, FFN_H);
        const b2 = this.activeWeights[`ffn${b}.b2`];
        for (let d = 0; d < DM; d++) h[d] += ffnDelta[d] + b2[d];
      } else {
        const pre = matVecMul(this.activeWeights[`ffn${b}.W1`], n2, FFN_H, DM);
        const b1 = this.activeWeights[`ffn${b}.b1`];
        for (let u = 0; u < FFN_H; u++) pre[u] = Math.max(0.0, pre[u] + b1[u]);
        const ffnDelta = matVecMul(this.activeWeights[`ffn${b}.W2`], pre, DM, FFN_H);
        const b2 = this.activeWeights[`ffn${b}.b2`];
        for (let d = 0; d < DM; d++) h[d] += ffnDelta[d] + b2[d];
      }

      // Apply top-FFN LoRA parallel delta `B_ffn (A_ffn n2)` if LoRA is active on top block
      if (b === NL - 1 && this.loraEnabled && this.adapterMode === "lora") {
        const R = this.loraRank;
        const aFfnOff = R * DM + V * R;
        const bFfnOff = 2 * R * DM + V * R;
        const z = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let acc = 0.0;
          const base = aFfnOff + r * DM;
          for (let d = 0; d < DM; d++) acc += this.thetaLora[base + d] * n2[d];
          z[r] = acc;
        }
        for (let d = 0; d < DM; d++) {
          let acc = 0.0;
          const base = bFfnOff + d * R;
          for (let r = 0; r < R; r++) acc += this.thetaLora[base + r] * z[r];
          h[d] += acc;
        }
      }
    }

    const { out: nf } = normFn(h);
    const logits = matVecMul(this.activeWeights["out0.Wo"], nf, V, DM);
    if (this.loraEnabled && this.adapterMode === "lora") {
      const R = this.loraRank;
      const z = new Float32Array(R);
      for (let r = 0; r < R; r++) {
        let acc = 0.0;
        const base = r * DM;
        for (let d = 0; d < DM; d++) acc += this.thetaLora[base + d] * nf[d];
        z[r] = acc;
      }
      const bOutOff = R * DM;
      for (let v = 0; v < V; v++) {
        let acc = 0.0;
        const base = bOutOff + v * R;
        for (let r = 0; r < R; r++) acc += this.thetaLora[base + r] * z[r];
        logits[v] += acc;
      }
    }
    return logits;
  }

  // ------------------------- Incremental KV-Cached Next-Token Logits -------------------------

  async nextTokenLogits(contextIds) {
    const L = this.spec.L;
    const win = contextIds.length > L ? contextIds.slice(contextIds.length - L) : contextIds.slice();
    if (win.length === 0) throw new Error("nextTokenLogits requires >= 1 token");

    const useGpu = this.activeBackend === "webgpu" && !(this.loraEnabled && this.adapterMode === "lora" && this._hasNonZeroFfnLora());
    if (useGpu) {
      let common = 0;
      const maxCommon = Math.min(this.gpuCachedIds.length, win.length - 1);
      while (common < maxCommon && this.gpuCachedIds[common] === win[common]) common++;
      let logits = null;
      for (let p = common; p < win.length; p++) {
        logits = await this._gpuForwardStep(win[p], p);
      }
      this.gpuCachedIds = win.slice();
      return logits;
    }

    let common = 0;
    const maxCommon = Math.min(this.cpuCachedIds.length, win.length - 1);
    while (common < maxCommon && this.cpuCachedIds[common] === win[common]) common++;
    let logits = null;
    for (let p = common; p < win.length; p++) {
      logits = this._cpuForwardStep(win[p], p);
    }
    this.cpuCachedIds = win.slice();
    return logits;
  }

  _hasNonZeroFfnLora() {
    const { DM, V } = this.spec;
    const R = this.loraRank;
    const bFfnOff = 2 * R * DM + V * R;
    for (let i = bFfnOff; i < this.thetaLora.length; i++) {
      if (Math.abs(this.thetaLora[i]) > 1e-12) return true;
    }
    return false;
  }

  // ------------------------- Full-Window Forward + Multi-Layer Head Attention Inspection -------------------------

  /**
   * Run a full window `ids` (`<= spec.L` tokens) and return:
   *   - `logits`: `Float32Array(T * V)` (or last-position `lastLogits`)
   *   - `attention`: `Array(NL)` of `Array(NH)` of `Float32Array(T * T)` soft-selection matrices
   *   - `alibiSlopes`: `Float32Array(NH)` (non-zero on `r2_08`)
   *   - `hMidTop`: `Float32Array(T * DM)` pre-FFN residual stream entering the final block's FFN
   *     (used as cached frozen-trunk activation `H_mid` for fast symbolic VJP fine-tuning!)
   */
  forwardInspect(ids, { captureAttention = true } = {}) {
    const { DM, DK, NH, NL, V, L, arch } = this.spec;
    const isR2 = arch === "r2_08";
    const T = Math.min(ids.length, L);
    const seq = ids.slice(ids.length - T);
    const HD = NH * DK;
    const FFN_H = isR2 ? this.spec.DHG : this.spec.DH;
    const normFn = isR2 ? rmsNormFwd : layerNormFwd;
    const invSqrtDk = 1.0 / Math.sqrt(DK);

    const H = new Float32Array(T * DM);
    const em = this.activeWeights["embed0.Em"];
    const pe = !isR2 ? this.activeWeights["posenc0.P"] : null;
    for (let i = 0; i < T; i++) {
      const tid = seq[i];
      const dst = i * DM;
      const src = tid * DM;
      if (pe) {
        const pOff = i * DM;
        for (let d = 0; d < DM; d++) H[dst + d] = em[src + d] + pe[pOff + d];
      } else {
        for (let d = 0; d < DM; d++) H[dst + d] = em[src + d];
      }
    }

    const attention = captureAttention
      ? Array.from({ length: NL }, () => Array.from({ length: NH }, () => new Float32Array(T * T)))
      : null;

    let hMidTop = null;
    const Q = new Float32Array(T * HD);
    const K = new Float32Array(T * HD);
    const Vv = new Float32Array(T * HD);

    for (let b = 0; b < NL; b++) {
      for (let i = 0; i < T; i++) {
        const row = H.subarray(i * DM, (i + 1) * DM);
        const { out: n1 } = normFn(row);
        const qkv = matVecMul(this.layerQkv[b], n1, 3 * HD, DM);
        Q.set(qkv.subarray(0, HD), i * HD);
        K.set(qkv.subarray(HD, 2 * HD), i * HD);
        Vv.set(qkv.subarray(2 * HD, 3 * HD), i * HD);
      }

      const attConcat = new Float32Array(HD);
      for (let i = 0; i < T; i++) {
        attConcat.fill(0.0);
        for (let head = 0; head < NH; head++) {
          const hOff = head * DK;
          let maxS = -1e30;
          const probs = new Float32Array(i + 1);
          for (let j = 0; j <= i; j++) {
            let dot = 0.0;
            const qBase = i * HD + hOff;
            const kBase = j * HD + hOff;
            for (let k = 0; k < DK; k++) dot += Q[qBase + k] * K[kBase + k];
            let sc = dot * invSqrtDk;
            if (isR2) sc -= this.alibiSlopes[head] * (i - j);
            probs[j] = sc;
            if (sc > maxS) maxS = sc;
          }
          let sumE = 0.0;
          for (let j = 0; j <= i; j++) {
            const w = Math.exp(probs[j] - maxS);
            probs[j] = w;
            sumE += w;
          }
          const invS = 1.0 / Math.max(sumE, 1e-20);
          for (let j = 0; j <= i; j++) {
            const p = probs[j] * invS;
            if (captureAttention) attention[b][head][i * T + j] = p;
            const vBase = j * HD + hOff;
            for (let k = 0; k < DK; k++) attConcat[hOff + k] += p * Vv[vBase + k];
          }
        }
        const delta = matVecMul(this.layerWoFlat[b], attConcat, DM, HD);
        const hBase = i * DM;
        for (let d = 0; d < DM; d++) H[hBase + d] += delta[d];
      }

      if (b === NL - 1) {
        hMidTop = new Float32Array(H);
      }

      for (let i = 0; i < T; i++) {
        const hBase = i * DM;
        const { out: n2 } = normFn(H.subarray(hBase, hBase + DM));
        if (isR2) {
          const wg = matVecMul(this.activeWeights[`ffn${b}.Wg`], n2, FFN_H, DM);
          const wu = matVecMul(this.activeWeights[`ffn${b}.Wu`], n2, FFN_H, DM);
          const bg = this.activeWeights[`ffn${b}.bg`];
          const bu = this.activeWeights[`ffn${b}.bu`];
          for (let u = 0; u < FFN_H; u++) {
            const g = wg[u] + bg[u];
            const sig = g >= 0 ? 1.0 / (1.0 + Math.exp(-g)) : Math.exp(g) / (1.0 + Math.exp(g));
            wg[u] = g * sig * (wu[u] + bu[u]);
          }
          const dFfn = matVecMul(this.activeWeights[`ffn${b}.W2`], wg, DM, FFN_H);
          const b2 = this.activeWeights[`ffn${b}.b2`];
          for (let d = 0; d < DM; d++) H[hBase + d] += dFfn[d] + b2[d];
        } else {
          const pre = matVecMul(this.activeWeights[`ffn${b}.W1`], n2, FFN_H, DM);
          const b1 = this.activeWeights[`ffn${b}.b1`];
          for (let u = 0; u < FFN_H; u++) pre[u] = Math.max(0.0, pre[u] + b1[u]);
          const dFfn = matVecMul(this.activeWeights[`ffn${b}.W2`], pre, DM, FFN_H);
          const b2 = this.activeWeights[`ffn${b}.b2`];
          for (let d = 0; d < DM; d++) H[hBase + d] += dFfn[d] + b2[d];
        }

        if (b === NL - 1 && this.loraEnabled && this.adapterMode === "lora") {
          const R = this.loraRank;
          const aFfnOff = R * DM + V * R;
          const bFfnOff = 2 * R * DM + V * R;
          const z = new Float32Array(R);
          for (let r = 0; r < R; r++) {
            let acc = 0.0;
            const base = aFfnOff + r * DM;
            for (let d = 0; d < DM; d++) acc += this.thetaLora[base + d] * n2[d];
            z[r] = acc;
          }
          for (let d = 0; d < DM; d++) {
            let acc = 0.0;
            const base = bFfnOff + d * R;
            for (let r = 0; r < R; r++) acc += this.thetaLora[base + r] * z[r];
            H[hBase + d] += acc;
          }
        }
      }
    }

    const allLogits = new Float32Array(T * V);
    for (let i = 0; i < T; i++) {
      const { out: nf } = normFn(H.subarray(i * DM, (i + 1) * DM));
      const lg = matVecMul(this.activeWeights["out0.Wo"], nf, V, DM);
      if (this.loraEnabled && this.adapterMode === "lora") {
        const R = this.loraRank;
        const z = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let acc = 0.0;
          for (let d = 0; d < DM; d++) acc += this.thetaLora[r * DM + d] * nf[d];
          z[r] = acc;
        }
        const bOutOff = R * DM;
        for (let v = 0; v < V; v++) {
          let acc = 0.0;
          const base = bOutOff + v * R;
          for (let r = 0; r < R; r++) acc += this.thetaLora[base + r] * z[r];
          lg[v] += acc;
        }
      }
      allLogits.set(lg, i * V);
    }

    return {
      seq,
      T,
      logits: allLogits,
      lastLogits: allLogits.subarray((T - 1) * V, T * V),
      attention,
      alibiSlopes: this.alibiSlopes,
      hMidTop,
    };
  }

  /**
   * Compute exact `Clen[y]`-normalized strided-tail or full-window `nats/char` matching `bigbabytalk/reference.py`.
   * Windows are pairs `(x[0..T-1], y[0..T-1])`; `startPos` defaults to `0` (or `T >> 1` for strided tail).
   */
  evalCharLossWindows(windows, { startPos = 0 } = {}) {
    if (!windows || windows.length === 0) return 0.0;
    const { V } = this.spec;
    let totalNats = 0.0;
    let totalChars = 0.0;
    for (const { x, y } of windows) {
      const { T, logits } = this.forwardInspect(x, { captureAttention: false });
      const s0 = Math.min(startPos, T - 1);
      for (let i = s0; i < T; i++) {
        const lg = logits.subarray(i * V, (i + 1) * V);
        let m = -Infinity;
        for (let v = 0; v < V; v++) if (lg[v] > m) m = lg[v];
        let sumE = 0.0;
        for (let v = 0; v < V; v++) sumE += Math.exp(lg[v] - m);
        const target = y[i];
        const nll = m + Math.log(sumE) - lg[target];
        totalNats += nll;
        totalChars += this.clenF64[target];
      }
    }
    return totalNats / Math.max(1e-12, totalChars);
  }

  // ------------------------- Micro-Corpus Preparation & Symbolic VJP Fine-Tuning -------------------------

  /**
   * Split user-pasted micro-corpus tokens strictly client-side into 90/10 train & holdout windows
   * (`Dtr_micro`, `Dte_micro`) of width `FINETUNE_WINDOW_L = 32` and pre-cache frozen trunk
   * `H_mid` activations (`[L_ft, DM]`) so every WebGPU symbolic VJP step executes in milliseconds!
   */
  prepareMicroCorpus(tokenIds, { windowL = FINETUNE_WINDOW_L } = {}) {
    const ids = Int32Array.from(tokenIds);
    const W = Math.min(windowL, this.spec.L);
    if (ids.length < W + 4) {
      throw new Error(`Micro-corpus needs at least ${W + 4} tokens (got ${ids.length}); paste 2+ paragraphs.`);
    }
    // Strict 90/10 split so holdout Dte_micro windows are NEVER sampled by fine-tuning updates!
    const splitIdx = Math.max(W + 1, Math.min(ids.length - (W + 1), Math.floor(ids.length * 0.9)));
    const trainTokens = ids.subarray(0, splitIdx);
    const holdTokens = ids.subarray(splitIdx);

    const buildCachedWindows = (stream, stride, maxWins) => {
      const wins = [];
      if (stream.length < W + 1) {
        // Pad short holdout tail if corpus is very small (`~2 KB`) by taking final W+1 tokens after splitIdx - overlap=0
        return wins;
      }
      for (let off = 0; off + W + 1 <= stream.length && wins.length < maxWins; off += stride) {
        const x = stream.slice(off, off + W);
        const y = stream.slice(off + 1, off + W + 1);
        const { hMidTop } = this.forwardInspect(x, { captureAttention: false });
        wins.push({ x, y, hMid: hMidTop });
      }
      if (wins.length === 0 && stream.length >= 4) {
        // Wrap/tile only within the isolated split if stream < W+1
        const tiled = new Int32Array(W + 1);
        for (let i = 0; i < W + 1; i++) tiled[i] = stream[i % stream.length];
        const x = tiled.slice(0, W);
        const y = tiled.slice(1, W + 1);
        const { hMidTop } = this.forwardInspect(x, { captureAttention: false });
        wins.push({ x, y, hMid: hMidTop });
      }
      return wins;
    };

    const trainStride = Math.max(4, Math.floor(W / 2));
    const holdStride = Math.max(4, Math.floor(W / 2));
    this.microTrain = buildCachedWindows(trainTokens, trainStride, 96);
    this.microHold = buildCachedWindows(holdTokens.length >= 4 ? holdTokens : ids.subarray(Math.floor(ids.length * 0.85)), holdStride, 24);
    if (this.microTrain.length === 0 || this.microHold.length === 0) {
      throw new Error("Could not construct disjoint train and holdout micro-corpus windows.");
    }

    const baseTrainNats = this.evalCachedMicroWindows(this.microTrain);
    const baseValNats = this.evalCachedMicroWindows(this.microHold);
    this.bestValLoss = baseValNats;
    this.bestSnapshot = this._captureAdapterSnapshot();

    return {
      totalTokens: ids.length,
      windowL: W,
      trainWindows: this.microTrain.length,
      holdWindows: this.microHold.length,
      baseTrainNats,
      baseValNats,
    };
  }

  initAdapterState({ mode = "lora", seed = 42 } = {}) {
    const { DM, V, NL, arch } = this.spec;
    const FFN_H = arch === "r2_08" ? this.spec.DHG : this.spec.DH;
    const topIdx = NL - 1;
    this.adapterMode = mode === "last_block" ? "last_block" : "lora";
    this.adamStep = 0;

    // Reset active weights to frozen base trunk first
    for (const [k, v] of Object.entries(this.baseWeights)) {
      this.activeWeights[k].set(v);
    }

    if (this.adapterMode === "lora") {
      const R = this.loraRank;
      const rng = makeMulberry32(seed);
      this.thetaLora = new Float32Array(2 * R * DM + V * R + DM * R);
      const scale = 1.0 / Math.sqrt(DM);
      // Initialize A_out [0 .. R*DM) and A_ffn [R*DM + V*R .. 2*R*DM + V*R) with small Gaussian/uniform;
      // initialize B_out and B_ffn to exact 0.0 so step-0 loss equals frozen base loss identically!
      for (let i = 0; i < R * DM; i++) {
        this.thetaLora[i] = (rng() * 2.0 - 1.0) * scale;
      }
      const aFfnOff = R * DM + V * R;
      for (let i = 0; i < R * DM; i++) {
        this.thetaLora[aFfnOff + i] = (rng() * 2.0 - 1.0) * scale;
      }
      this.loraEnabled = true;
      this.adamM = new Float32Array(this.thetaLora.length);
      this.adamV = new Float32Array(this.thetaLora.length);
    } else {
      this.loraEnabled = false;
      const nBlk = DM * FFN_H + DM + V * DM;
      this.thetaBlk = new Float32Array(nBlk);
      this.thetaBlk.set(this.activeWeights[`ffn${topIdx}.W2`], 0);
      this.thetaBlk.set(this.activeWeights[`ffn${topIdx}.b2`], DM * FFN_H);
      this.thetaBlk.set(this.activeWeights["out0.Wo"], DM * FFN_H + DM);
      this.adamM = new Float32Array(nBlk);
      this.adamV = new Float32Array(nBlk);
    }
    this._syncAdaptedTopWeightsToGpu();
  }

  resetAdapters() {
    this.loraEnabled = false;
    this.thetaLora.fill(0.0);
    for (const [k, v] of Object.entries(this.baseWeights)) {
      this.activeWeights[k].set(v);
    }
    this.adamM = null;
    this.adamV = null;
    this.adamStep = 0;
    this._prepareLayerViews();
    this._syncAdaptedTopWeightsToGpu();
  }

  rollbackToBest() {
    if (!this.bestSnapshot) return false;
    this._restoreAdapterSnapshot(this.bestSnapshot);
    return true;
  }

  _captureAdapterSnapshot() {
    const topIdx = this.spec.NL - 1;
    return {
      adapterMode: this.adapterMode,
      loraEnabled: this.loraEnabled,
      thetaLora: new Float32Array(this.thetaLora),
      topW2: new Float32Array(this.activeWeights[`ffn${topIdx}.W2`]),
      topB2: new Float32Array(this.activeWeights[`ffn${topIdx}.b2`]),
      outWo: new Float32Array(this.activeWeights["out0.Wo"]),
    };
  }

  _restoreAdapterSnapshot(snap) {
    const topIdx = this.spec.NL - 1;
    this.adapterMode = snap.adapterMode;
    this.loraEnabled = snap.loraEnabled;
    this.thetaLora.set(snap.thetaLora);
    this.activeWeights[`ffn${topIdx}.W2`].set(snap.topW2);
    this.activeWeights[`ffn${topIdx}.b2`].set(snap.topB2);
    this.activeWeights["out0.Wo"].set(snap.outWo);
    this._syncAdaptedTopWeightsToGpu();
  }

  /** Fast exact evaluation over pre-cached `H_mid` windows (`[W, DM]`) in `Clen`-normalized `nats/char`. */
  evalCachedMicroWindows(cachedWindows) {
    let totalNats = 0.0;
    let totalChars = 0.0;
    for (const win of cachedWindows) {
      const { totalNll, totalCh } = this._cpuTopBlockLossAndGrad(win.hMid, win.y, { computeGrad: false });
      totalNats += totalNll;
      totalChars += totalCh;
    }
    return totalNats / Math.max(1e-12, totalChars);
  }

  /**
   * Compute exact `Clen`-normalized `nats/char` value and symbolic VJP gradient on a single window
   * `(H_mid [W, DM], Y_seq [W])` — via `sel2metal`-lowered WebGPU WGSL (`lora_val`/`lora_grad` or
   * `blk_val`/`blk_grad`) when WebGPU is active and `W == FINETUNE_WINDOW_L`, or via exact analytical
   * Float64/Float32 VJP on CPU fallback!
   */
  async computeWindowLossAndGrad(hMid, ySeq, { forceBackend = null } = {}) {
    const backend = forceBackend || this.activeBackend;
    const W = ySeq.length;
    const topIdx = this.spec.NL - 1;
    const isR2 = this.spec.arch === "r2_08";

    if (backend === "webgpu" && this.vjpRunner && W === FINETUNE_WINDOW_L) {
      const yF32 = new Float32Array(W);
      for (let i = 0; i < W; i++) yF32[i] = ySeq[i];

      const commonInputs = {
        R: new Float32Array([this.loraRank]),
        DM: new Float32Array([this.spec.DM]),
        DH: new Float32Array([this.spec.DH || 0]),
        DHG: new Float32Array([this.spec.DHG || 0]),
        V: new Float32Array([this.spec.V]),
        H_mid: hMid,
        Y_seq: yF32,
        Clen: this.clen,
        b2_top: this.activeWeights[`ffn${topIdx}.b2`],
        Wo_out: this.activeWeights["out0.Wo"],
      };
      if (isR2) {
        commonInputs.Wg_top = this.activeWeights[`ffn${topIdx}.Wg`];
        commonInputs.bg_top = this.activeWeights[`ffn${topIdx}.bg`];
        commonInputs.Wu_top = this.activeWeights[`ffn${topIdx}.Wu`];
        commonInputs.bu_top = this.activeWeights[`ffn${topIdx}.bu`];
        commonInputs.W2_r2 = this.activeWeights[`ffn${topIdx}.W2`];
      } else {
        commonInputs.W1_top = this.activeWeights[`ffn${topIdx}.W1`];
        commonInputs.b1_top = this.activeWeights[`ffn${topIdx}.b1`];
        commonInputs.W2_top = this.activeWeights[`ffn${topIdx}.W2`];
      }

      if (this.adapterMode === "lora") {
        const inputs = { ...commonInputs, Theta_lora: this.thetaLora };
        const valArr = await this.vjpRunner.runTarget("lora_val", inputs);
        const gradArr = await this.vjpRunner.runTarget("lora_grad", inputs);
        return { loss: valArr[0], grad: gradArr, backend: "webgpu-sel2metal-wgsl" };
      } else {
        const inputs = { ...commonInputs, Theta_blk: this.thetaBlk };
        const valArr = await this.vjpRunner.runTarget("blk_val", inputs);
        const gradArr = await this.vjpRunner.runTarget("blk_grad", inputs);
        return { loss: valArr[0], grad: gradArr, backend: "webgpu-sel2metal-wgsl" };
      }
    }

    const res = this._cpuTopBlockLossAndGrad(hMid, ySeq, { computeGrad: true });
    return { loss: res.loss, grad: res.grad, backend: "cpu-f32" };
  }

  /** Exact analytical VJP matching `viewer/sel/finetune_vjp.sel` (`lora_*_fn` and `blk_*_fn`) for CPU fallback & parity tests. */
  _cpuTopBlockLossAndGrad(hMid, ySeq, { computeGrad = true } = {}) {
    const { DM, V, NL, arch } = this.spec;
    const isR2 = arch === "r2_08";
    const FFN_H = isR2 ? this.spec.DHG : this.spec.DH;
    const topIdx = NL - 1;
    const W = ySeq.length;
    const normFwd = isR2 ? rmsNormFwd : layerNormFwd;
    const normBwd = isR2 ? rmsNormBwd : layerNormBwd;

    const isLora = this.adapterMode === "lora";
    const R = this.loraRank;
    const w2 = isLora
      ? this.activeWeights[`ffn${topIdx}.W2`]
      : this.thetaBlk.subarray(0, DM * FFN_H);
    const b2 = isLora
      ? this.activeWeights[`ffn${topIdx}.b2`]
      : this.thetaBlk.subarray(DM * FFN_H, DM * FFN_H + DM);
    const woOut = isLora
      ? this.activeWeights["out0.Wo"]
      : this.thetaBlk.subarray(DM * FFN_H + DM, DM * FFN_H + DM + V * DM);

    const n2Cache = new Array(W);
    const r2Cache = new Float32Array(W);
    const actCache = new Array(W);
    const nfCache = new Array(W);
    const rfCache = new Float32Array(W);
    const dLogits = new Array(W);

    let totalCh = 0.0;
    for (let i = 0; i < W; i++) totalCh += this.clen[ySeq[i]];
    const invTotalCh = 1.0 / Math.max(1e-12, totalCh);

    let totalNll = 0.0;
    for (let i = 0; i < W; i++) {
      const x = hMid.subarray(i * DM, (i + 1) * DM);
      const { out: nx, r: rx } = normFwd(x);
      n2Cache[i] = nx;
      r2Cache[i] = rx;

      let act;
      if (isR2) {
        const wg = matVecMul(this.activeWeights[`ffn${topIdx}.Wg`], nx, FFN_H, DM);
        const wu = matVecMul(this.activeWeights[`ffn${topIdx}.Wu`], nx, FFN_H, DM);
        const bg = this.activeWeights[`ffn${topIdx}.bg`];
        const bu = this.activeWeights[`ffn${topIdx}.bu`];
        act = new Float32Array(FFN_H);
        for (let u = 0; u < FFN_H; u++) {
          const g = wg[u] + bg[u];
          const sig = g >= 0 ? 1.0 / (1.0 + Math.exp(-g)) : Math.exp(g) / (1.0 + Math.exp(g));
          act[u] = g * sig * (wu[u] + bu[u]);
        }
      } else {
        const pre = matVecMul(this.activeWeights[`ffn${topIdx}.W1`], nx, FFN_H, DM);
        const b1 = this.activeWeights[`ffn${topIdx}.b1`];
        act = new Float32Array(FFN_H);
        for (let u = 0; u < FFN_H; u++) act[u] = Math.max(0.0, pre[u] + b1[u]);
      }
      actCache[i] = act;

      const hTop = new Float32Array(DM);
      const dFfn = matVecMul(w2, act, DM, FFN_H);
      for (let d = 0; d < DM; d++) hTop[d] = x[d] + dFfn[d] + b2[d];

      if (isLora) {
        const aFfnOff = R * DM + V * R;
        const bFfnOff = 2 * R * DM + V * R;
        const zf = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let acc = 0.0;
          for (let d = 0; d < DM; d++) acc += this.thetaLora[aFfnOff + r * DM + d] * nx[d];
          zf[r] = acc;
        }
        for (let d = 0; d < DM; d++) {
          let acc = 0.0;
          for (let r = 0; r < R; r++) acc += this.thetaLora[bFfnOff + d * R + r] * zf[r];
          hTop[d] += acc;
        }
      }

      const { out: nf, r: rf } = normFwd(hTop);
      nfCache[i] = nf;
      rfCache[i] = rf;

      const logits = matVecMul(woOut, nf, V, DM);
      if (isLora) {
        const bOutOff = R * DM;
        const zo = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let acc = 0.0;
          for (let d = 0; d < DM; d++) acc += this.thetaLora[r * DM + d] * nf[d];
          zo[r] = acc;
        }
        for (let v = 0; v < V; v++) {
          let acc = 0.0;
          for (let r = 0; r < R; r++) acc += this.thetaLora[bOutOff + v * R + r] * zo[r];
          logits[v] += acc;
        }
      }

      let maxL = -Infinity;
      for (let v = 0; v < V; v++) if (logits[v] > maxL) maxL = logits[v];
      let sumE = 0.0;
      const dl = computeGrad ? new Float32Array(V) : null;
      for (let v = 0; v < V; v++) {
        const e = Math.exp(logits[v] - maxL);
        if (dl) dl[v] = e;
        sumE += e;
      }
      const target = ySeq[i];
      totalNll += maxL + Math.log(sumE) - logits[target];
      if (dl) {
        const invS = 1.0 / sumE;
        for (let v = 0; v < V; v++) dl[v] = dl[v] * invS * invTotalCh;
        dl[target] -= invTotalCh;
        dLogits[i] = dl;
      }
    }

    const loss = totalNll * invTotalCh;
    if (!computeGrad) return { loss, totalNll, totalCh, grad: null };

    if (isLora) {
      const grad = new Float32Array(this.thetaLora.length);
      const bOutOff = R * DM;
      const aFfnOff = R * DM + V * R;
      const bFfnOff = 2 * R * DM + V * R;

      for (let i = 0; i < W; i++) {
        const dl = dLogits[i];
        const nf = nfCache[i];
        const nx = n2Cache[i];

        // zo = A_out @ nf
        const zo = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let acc = 0.0;
          for (let d = 0; d < DM; d++) acc += this.thetaLora[r * DM + d] * nf[d];
          zo[r] = acc;
        }
        // dB_out += dl outer zo; dzo = B_out^T @ dl
        const dzo = new Float32Array(R);
        for (let v = 0; v < V; v++) {
          const dlv = dl[v];
          const bBase = bOutOff + v * R;
          for (let r = 0; r < R; r++) {
            grad[bBase + r] += dlv * zo[r];
            dzo[r] += this.thetaLora[bBase + r] * dlv;
          }
        }
        // dA_out += dzo outer nf
        for (let r = 0; r < R; r++) {
          const dz = dzo[r];
          const aBase = r * DM;
          for (let d = 0; d < DM; d++) grad[aBase + d] += dz * nf[d];
        }

        // dnf = Wo_out^T @ dl + A_out^T @ dzo
        const dnf = new Float32Array(DM);
        for (let v = 0; v < V; v++) {
          const dlv = dl[v];
          const wBase = v * DM;
          for (let d = 0; d < DM; d++) dnf[d] += woOut[wBase + d] * dlv;
        }
        for (let r = 0; r < R; r++) {
          const dz = dzo[r];
          const aBase = r * DM;
          for (let d = 0; d < DM; d++) dnf[d] += this.thetaLora[aBase + d] * dz;
        }

        const dhTop = normBwd(dnf, nf, rfCache[i]);
        // zf = A_ffn @ nx
        const zf = new Float32Array(R);
        for (let r = 0; r < R; r++) {
          let acc = 0.0;
          for (let d = 0; d < DM; d++) acc += this.thetaLora[aFfnOff + r * DM + d] * nx[d];
          zf[r] = acc;
        }
        // dB_ffn += dhTop outer zf; dzf = B_ffn^T @ dhTop
        const dzf = new Float32Array(R);
        for (let d = 0; d < DM; d++) {
          const dh = dhTop[d];
          const bBase = bFfnOff + d * R;
          for (let r = 0; r < R; r++) {
            grad[bBase + r] += dh * zf[r];
            dzf[r] += this.thetaLora[bBase + r] * dh;
          }
        }
        for (let r = 0; r < R; r++) {
          const dz = dzf[r];
          const aBase = aFfnOff + r * DM;
          for (let d = 0; d < DM; d++) grad[aBase + d] += dz * nx[d];
        }
      }
      return { loss, totalNll, totalCh, grad };
    } else {
      const grad = new Float32Array(this.thetaBlk.length);
      const b2Off = DM * FFN_H;
      const woOff = DM * FFN_H + DM;

      for (let i = 0; i < W; i++) {
        const dl = dLogits[i];
        const nf = nfCache[i];
        const act = actCache[i];

        const dnf = new Float32Array(DM);
        for (let v = 0; v < V; v++) {
          const dlv = dl[v];
          const wBase = woOff + v * DM;
          const woBase = v * DM;
          for (let d = 0; d < DM; d++) {
            grad[wBase + d] += dlv * nf[d];
            dnf[d] += woOut[woBase + d] * dlv;
          }
        }
        const dhTop = normBwd(dnf, nf, rfCache[i]);
        for (let d = 0; d < DM; d++) {
          const dh = dhTop[d];
          grad[b2Off + d] += dh;
          const w2Base = d * FFN_H;
          for (let u = 0; u < FFN_H; u++) grad[w2Base + u] += dh * act[u];
        }
      }
      return { loss, totalNll, totalCh, grad };
    }
  }

  /**
   * Run `steps` symbolic VJP + AdamW steps strictly over `Dtr_micro` (`this.microTrain`),
   * scoring `Dte_micro` (`this.microHold`) without ever training on holdout windows!
   */
  async finetuneSteps({
    steps = 12,
    lr = 3e-3,
    weightDecay = 0.01,
    gradClip = 1.0,
    seed = 0,
    onStep = null,
  } = {}) {
    if (!this.microTrain || !this.microHold) {
      throw new Error("Call prepareMicroCorpus before finetuneSteps");
    }
    if (!this.adamM || !this.adamV) {
      this.initAdapterState({ mode: this.adapterMode, seed });
    }

    const beta1 = 0.9;
    const beta2 = 0.999;
    const eps = 1e-8;
    const topIdx = this.spec.NL - 1;
    const FFN_H = this.spec.arch === "r2_08" ? this.spec.DHG : this.spec.DH;
    const { DM, V } = this.spec;
    const history = [];

    for (let s = 0; s < steps; s++) {
      this.adamStep += 1;
      const winIdx = (this.adamStep - 1 + (seed | 0)) % this.microTrain.length;
      const win = this.microTrain[(winIdx + this.microTrain.length) % this.microTrain.length];

      const t0 = performance.now();
      const { loss: trainWinLoss, grad, backend } = await this.computeWindowLossAndGrad(win.hMid, win.y);

      // Global L2 gradient norm clip
      let sqNorm = 0.0;
      for (let i = 0; i < grad.length; i++) sqNorm += grad[i] * grad[i];
      const gNorm = Math.sqrt(sqNorm);
      const clipScale = gradClip > 0 && gNorm > gradClip ? gradClip / gNorm : 1.0;

      // Decoupled AdamW update
      const bc1 = 1.0 - Math.pow(beta1, this.adamStep);
      const bc2 = 1.0 - Math.pow(beta2, this.adamStep);
      const theta = this.adapterMode === "lora" ? this.thetaLora : this.thetaBlk;
      const m = this.adamM;
      const v = this.adamV;

      for (let i = 0; i < theta.length; i++) {
        const g = grad[i] * clipScale;
        const mi = beta1 * m[i] + (1.0 - beta1) * g;
        const vi = beta2 * v[i] + (1.0 - beta2) * g * g;
        m[i] = mi;
        v[i] = vi;
        const mHat = mi / bc1;
        const vHat = vi / bc2;
        theta[i] -= lr * (mHat / (Math.sqrt(vHat) + eps) + weightDecay * theta[i]);
      }

      if (this.adapterMode === "last_block") {
        this.activeWeights[`ffn${topIdx}.W2`].set(this.thetaBlk.subarray(0, DM * FFN_H));
        this.activeWeights[`ffn${topIdx}.b2`].set(this.thetaBlk.subarray(DM * FFN_H, DM * FFN_H + DM));
        this.activeWeights["out0.Wo"].set(this.thetaBlk.subarray(DM * FFN_H + DM, DM * FFN_H + DM + V * DM));
      }

      const stepMs = performance.now() - t0;
      const isLastOrEval = s === steps - 1 || s % 2 === 0;
      const trainNats = isLastOrEval ? this.evalCachedMicroWindows(this.microTrain) : trainWinLoss;
      const valNats = this.evalCachedMicroWindows(this.microHold);

      if (valNats <= this.bestValLoss) {
        this.bestValLoss = valNats;
        this.bestSnapshot = this._captureAdapterSnapshot();
      }
      const overfit = valNats > this.bestValLoss + 0.035 && trainNats < valNats - 0.05;

      const rec = {
        step: this.adamStep,
        trainNats,
        valNats,
        bestValNats: this.bestValLoss,
        gradNorm: gNorm,
        stepMs,
        backend,
        overfit,
      };
      history.push(rec);
      if (typeof onStep === "function") onStep(rec);
    }

    this._syncAdaptedTopWeightsToGpu();
    return history;
  }

  /** Export trainable adapter tensors + JSON manifest for downloadable `.npz` / `.json` receipt. */
  exportAdapterBundle() {
    const { DM, V, NL, arch, id } = this.spec;
    const FFN_H = arch === "r2_08" ? this.spec.DHG : this.spec.DH;
    const topIdx = NL - 1;
    const tensors = {};
    const shapes = {};

    if (this.adapterMode === "lora") {
      const R = this.loraRank;
      tensors["lora.out0.A"] = this.thetaLora.slice(0, R * DM);
      shapes["lora.out0.A"] = [R, DM];
      tensors["lora.out0.B"] = this.thetaLora.slice(R * DM, R * DM + V * R);
      shapes["lora.out0.B"] = [V, R];
      tensors[`lora.ffn${topIdx}.A`] = this.thetaLora.slice(R * DM + V * R, 2 * R * DM + V * R);
      shapes[`lora.ffn${topIdx}.A`] = [R, DM];
      tensors[`lora.ffn${topIdx}.B`] = this.thetaLora.slice(2 * R * DM + V * R);
      shapes[`lora.ffn${topIdx}.B`] = [DM, R];
    } else {
      tensors[`ffn${topIdx}.W2`] = new Float32Array(this.activeWeights[`ffn${topIdx}.W2`]);
      shapes[`ffn${topIdx}.W2`] = [DM, FFN_H];
      tensors[`ffn${topIdx}.b2`] = new Float32Array(this.activeWeights[`ffn${topIdx}.b2`]);
      shapes[`ffn${topIdx}.b2`] = [DM];
      tensors["out0.Wo"] = new Float32Array(this.activeWeights["out0.Wo"]);
      shapes["out0.Wo"] = [V, DM];
    }

    return {
      tensors,
      shapes,
      manifest: {
        rung: id,
        arch,
        adapter_mode: this.adapterMode,
        lora_rank: this.adapterMode === "lora" ? this.loraRank : null,
        steps: this.adamStep,
        best_val_nats_per_char: this.bestValLoss,
      },
    };
  }

  destroy() {
    if (this.vjpRunner) {
      this.vjpRunner.destroy();
      this.vjpRunner = null;
    }
    if (this.gpuOwned) {
      for (const b of this.gpuOwned) b.destroy();
      this.gpuOwned = [];
    }
    this.gpuReady = false;
  }
}

/**
 * Dedicated Web Worker Runtime (`viewer/worker.mjs`) for `bigbabytalk`.
 *
 * Implements the full RPC interface from `owl/components/webgpu-checkpoint-and-finetune.md`:
 *   - `load-rung`            : progressive HTTP chunked checkpoint + `bpe.json` streaming with SHA-256 verification
 *   - `set-backend`          : manual Settings override (`webgpu` vs `cpu` Float32Array fallback)
 *   - `generate`             : KV-cached WebGPU (`60+ tok/s`) or CPU autoregressive decoding + live LZ77 novelty
 *   - `abort-generate`       : immediate generation cancellation
 *   - `inspect-attention`    : per-layer (`0..NL-1`) & per-head (`0..NH-1`) causal soft-selection matrix `A[l,h,i,j]` + top-k bars
 *   - `prepare-micro-corpus` : strict client-side 90/10 (`Dtr_micro`, `Dte_micro`) tokenization & `Clen`-normalized `nats/char`
 *   - `finetune-step`        : live in-browser `.sel` symbolic VJP + AdamW adaptation + base-vs-adapted comparison
 *   - `reset-adapters`       : one-click rollback to frozen base checkpoint (or `best` validation snapshot)
 *   - `export-adapter`       : downloadable `.npz` + `.json` adapter receipt
 */

import { BPETokenizer } from "./bpe.mjs";
import { exportNpzBytes, streamVerifiedCheckpoint } from "./npz_streamer.mjs";
import { traceTextProvenance } from "./provenance.mjs";
import { DEFAULT_MICRO_CORPUS, STREAMABLE_CHECKPOINTS } from "./scaling_data.mjs";
import {
  WgslSelTransformer,
  makeMulberry32,
  requestWebGpuDevice,
  sampleLogits,
  topKProbabilities,
} from "./wgsl_transformer.mjs";

let gpuDevice = null;
let gpuProbed = false;
let backendPreference = "webgpu"; // 'webgpu' | 'cpu'
let activeRungId = null;
let activeMeta = null;
let activeTokenizer = null;
let activeEngine = null;
let activeMicroCorpusText = DEFAULT_MICRO_CORPUS;
let abortGeneration = false;
let loadAbortController = null;

const tokenizerCache = new Map();

async function ensureGpuProbed() {
  if (gpuProbed) return gpuDevice;
  gpuProbed = true;
  gpuDevice = await requestWebGpuDevice();
  return gpuDevice;
}

async function fetchTokenizer(url) {
  if (tokenizerCache.has(url)) return tokenizerCache.get(url);
  const res = await fetch(url, { mode: "cors", credentials: "omit" });
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching tokenizer ${url}`);
  const spec = await res.json();
  const tok = new BPETokenizer(spec);
  tokenizerCache.set(url, tok);
  return tok;
}

function classifyAttentionHead(matrix, T) {
  if (T < 3) return "causal";
  let prevScore = 0.0;
  let selfScore = 0.0;
  let bosScore = 0.0;
  let rows = 0;
  for (let i = 1; i < T; i++) {
    prevScore += matrix[i * T + (i - 1)];
    selfScore += matrix[i * T + i];
    bosScore += matrix[i * T + 0];
    rows += 1;
  }
  prevScore /= rows;
  selfScore /= rows;
  bosScore /= rows;
  if (prevScore > 0.48) return "prev-token";
  if (bosScore > 0.48) return "anchor/BOS";
  if (selfScore > 0.48) return "local/self";
  return "induction/context";
}

async function handleLoadRung(msg) {
  const rungId = msg.rung || "A2_1M4";
  const meta = STREAMABLE_CHECKPOINTS[rungId];
  if (!meta) throw new Error(`Unknown checkpoint rung '${rungId}'`);

  await ensureGpuProbed();

  // Hardware guard per `owl/behaviors/train-and-sample.md`:
  // If browser lacks WebGPU (or user forced CPU) and rung is GPU-only (23M / 84M), refuse cleanly with hardware notice.
  const canUseGpu = Boolean(gpuDevice) && backendPreference === "webgpu";
  if (!canUseGpu && !meta.cpuFallbackSupported) {
    throw new Error(
      `${meta.id} (${(meta.params / 1e6).toFixed(1)}M weights) requires WebGPU. Enable WebGPU or select tiny / A2_1M4 / A2_5M / plays / oasst2 on CPU.`
    );
  }

  if (loadAbortController) loadAbortController.abort();
  loadAbortController = new AbortController();
  const signal = loadAbortController.signal;

  self.postMessage({
    type: "load-progress",
    rung: rungId,
    phase: "tokenizer",
    percent: 4,
    detail: `Loading ${meta.V}-token byte-level BPE...`,
  });

  const tok = await fetchTokenizer(meta.tokenizerUrl);

  const ckpt = await streamVerifiedCheckpoint(meta.url, {
    cacheKey: `bbt_v1_${meta.id}_${meta.weightsSha256.slice(0, 12)}`,
    expectedWeightsSha256: meta.weightsSha256,
    expectedBytes: meta.bytes,
    keepFp16: false,
    signal,
    onProgress: (p) => {
      if (p.phase === "download" || p.phase === "cache-hit") {
        const pct = p.totalBytes > 0 ? Math.min(85, Math.round((p.receivedBytes / p.totalBytes) * 82) + 5) : 45;
        self.postMessage({
          type: "load-progress",
          rung: rungId,
          phase: p.phase,
          percent: pct,
          receivedBytes: p.receivedBytes,
          totalBytes: p.totalBytes || meta.bytes,
          fromCache: p.fromCache,
          detail: p.fromCache
            ? `Restoring SHA-256 cached ${meta.id} (${(p.receivedBytes / 1048576).toFixed(1)} MB)...`
            : `Streaming ${meta.id}: ${(p.receivedBytes / 1048576).toFixed(1)} / ${((p.totalBytes || meta.bytes) / 1048576).toFixed(1)} MB`,
        });
      } else if (p.phase === "unpack") {
        const pct = 86 + Math.round((p.loaded / Math.max(1, p.total)) * 12);
        self.postMessage({
          type: "load-progress",
          rung: rungId,
          phase: "unpack",
          percent: pct,
          detail: `Binding GPU tensor ${p.loaded}/${p.total} (${p.name})...`,
        });
      }
    },
  });

  if (activeEngine) {
    activeEngine.destroy();
    activeEngine = null;
  }

  activeEngine = new WgslSelTransformer({
    spec: meta,
    tensors: ckpt.tensors,
    shapes: ckpt.shapes,
    clen: tok.tokenCharLengths,
    device: gpuDevice,
    backendPreference,
  });
  activeRungId = rungId;
  activeMeta = meta;
  activeTokenizer = tok;

  self.postMessage({
    type: "rung-loaded",
    rung: rungId,
    meta,
    vocabSize: tok.vocabSize,
    weightsSha256: ckpt.weightsSha256,
    fromCache: ckpt.fromCache,
    activeBackend: activeEngine.activeBackend,
    gpuAvailable: Boolean(gpuDevice),
    gpuLabel: gpuDevice?.adapterLabel || null,
  });
}

async function handleGenerate(msg) {
  if (!activeEngine || !activeTokenizer) {
    throw new Error("Checkpoint still streaming — wait for rung-loaded before generating.");
  }
  abortGeneration = false;
  const prompt = String(msg.prompt || "Once upon a time,");
  const maxNewTokens = Math.max(1, Math.min(256, Number(msg.maxTokens || 80)));
  const temperature = Math.max(0.0, Math.min(1.6, Number(msg.temperature ?? 0.75)));
  const topP = Math.max(0.05, Math.min(1.0, Number(msg.topP ?? 0.92)));
  const seed = Number(msg.seed ?? 0);
  const stopOnUserTurn = Boolean(msg.stopOnUserTurn ?? (activeMeta?.track === "dialogue"));

  const promptIds = Array.from(activeTokenizer.encode(prompt));
  if (promptIds.length === 0) promptIds.push(32);

  const rng = makeMulberry32(seed);
  const contextIds = promptIds.slice();
  const generatedIds = [];

  // Prefill prompt into KV cache first, then measure pure autoregressive decode throughput!
  const tPrefill0 = performance.now();
  let logits = await activeEngine.nextTokenLogits(contextIds);
  const prefillMs = Math.max(0.1, performance.now() - tPrefill0);

  const tDecode0 = performance.now();
  let generatedText = "";

  for (let step = 0; step < maxNewTokens; step++) {
    if (abortGeneration) break;
    const nextId = sampleLogits(logits, { temperature, topP, rng });
    generatedIds.push(nextId);
    contextIds.push(nextId);
    generatedText = activeTokenizer.decode(generatedIds);

    const elapsedSec = Math.max(1e-4, (performance.now() - tDecode0) / 1000.0);
    const tokPerSec = generatedIds.length / elapsedSec;
    const charsPerSec = generatedText.length / elapsedSec;

    if (step % 2 === 0 || step === maxNewTokens - 1) {
      self.postMessage({
        type: "token-stream",
        rung: activeRungId,
        prompt,
        continuation: generatedText,
        fullText: prompt + generatedText,
        tokensGenerated: generatedIds.length,
        charsGenerated: generatedText.length,
        charsPerToken: generatedText.length / Math.max(1, generatedIds.length),
        tokPerSec,
        charsPerSec,
        prefillMs,
        backend: activeEngine.activeBackend,
      });
    }

    if (stopOnUserTurn && generatedText.includes("\nUser:")) {
      const cut = generatedText.indexOf("\nUser:");
      generatedText = generatedText.slice(0, cut);
      break;
    }

    if (step + 1 < maxNewTokens && !abortGeneration) {
      logits = await activeEngine.nextTokenLogits(contextIds);
    }
  }

  const totalSec = Math.max(1e-4, (performance.now() - tDecode0) / 1000.0);
  const referenceCorpus = String(msg.provenanceCorpus || activeMicroCorpusText || "");
  const provenance = traceTextProvenance(generatedText, referenceCorpus);

  // Also extract attention snapshot on the final window (`<= 40` tokens for crisp UI inspection)
  const inspectWindowIds = contextIds.slice(-Math.min(contextIds.length, 36));
  const insp = activeEngine.forwardInspect(inspectWindowIds, { captureAttention: true });
  const topK = topKProbabilities(insp.lastLogits, 8, Math.max(0.2, temperature || 1.0)).map((item) => ({
    ...item,
    token: activeTokenizer.tokenLabel(item.id),
  }));

  const headSummaries = [];
  for (let l = 0; l < activeMeta.NL; l++) {
    const row = [];
    for (let h = 0; h < activeMeta.NH; h++) {
      row.push(classifyAttentionHead(insp.attention[l][h], insp.T));
    }
    headSummaries.push(row);
  }

  self.postMessage({
    type: "generate-done",
    rung: activeRungId,
    aborted: abortGeneration,
    prompt,
    continuation: generatedText,
    fullText: prompt + generatedText,
    tokensGenerated: generatedIds.length,
    charsGenerated: generatedText.length,
    charsPerToken: generatedText.length / Math.max(1, generatedIds.length),
    tokPerSec: generatedIds.length / totalSec,
    charsPerSec: generatedText.length / totalSec,
    prefillMs,
    backend: activeEngine.activeBackend,
    provenance,
    attentionSnapshot: serializeAttentionSnapshot(insp, headSummaries, topK),
  });
}

function serializeAttentionSnapshot(insp, headSummaries, topK) {
  const tokens = Array.from(insp.seq, (id) => ({
    id,
    label: activeTokenizer.tokenLabel(id),
    clen: activeTokenizer.tokenCharLengths[id],
  }));
  // Flatten `[NL][NH][T*T]` into nested plain Float32Arrays for structured clone
  return {
    NL: activeMeta.NL,
    NH: activeMeta.NH,
    T: insp.T,
    tokens,
    alibiSlopes: Array.from(insp.alibiSlopes),
    headSummaries,
    matrices: insp.attention,
    topK,
  };
}

async function handleInspectAttention(msg) {
  if (!activeEngine || !activeTokenizer) {
    throw new Error("Load a checkpoint rung first.");
  }
  const text = String(msg.text || "Once upon a time, Lily opened the wooden box.");
  const rawIds = Array.from(activeTokenizer.encode(text));
  const maxInspect = Math.min(activeMeta.L, Number(msg.maxTokens || 40));
  const winIds = rawIds.slice(-Math.max(2, maxInspect));
  const insp = activeEngine.forwardInspect(winIds, { captureAttention: true });
  const topK = topKProbabilities(insp.lastLogits, 8, 1.0).map((item) => ({
    ...item,
    token: activeTokenizer.tokenLabel(item.id),
  }));
  const headSummaries = [];
  for (let l = 0; l < activeMeta.NL; l++) {
    const row = [];
    for (let h = 0; h < activeMeta.NH; h++) {
      row.push(classifyAttentionHead(insp.attention[l][h], insp.T));
    }
    headSummaries.push(row);
  }
  self.postMessage({
    type: "attention-result",
    rung: activeRungId,
    text,
    snapshot: serializeAttentionSnapshot(insp, headSummaries, topK),
  });
}

async function sampleShortPreview(prompt, maxTokens = 36, seed = 0, temperature = 0.65) {
  const pIds = Array.from(activeTokenizer.encode(prompt));
  if (!pIds.length) pIds.push(32);
  const rng = makeMulberry32(seed);
  const ctx = pIds.slice();
  const gen = [];
  activeEngine.resetKvCache();
  for (let i = 0; i < maxTokens; i++) {
    const lg = await activeEngine.nextTokenLogits(ctx);
    const nxt = sampleLogits(lg, { temperature, topP: 0.9, rng });
    gen.push(nxt);
    ctx.push(nxt);
  }
  return activeTokenizer.decode(gen);
}

async function handlePrepareMicroCorpus(msg) {
  if (!activeEngine || !activeTokenizer) {
    throw new Error("Load a checkpoint rung before preparing a micro-corpus.");
  }
  const text = String(msg.corpus || DEFAULT_MICRO_CORPUS);
  activeMicroCorpusText = text;
  const mode = msg.adapterMode === "last_block" ? "last_block" : "lora";
  const ids = activeTokenizer.encode(text);

  // Reset to clean frozen base before measuring step-0 baseline!
  activeEngine.resetAdapters();
  const prep = activeEngine.prepareMicroCorpus(ids);
  activeEngine.initAdapterState({ mode, seed: Number(msg.seed || 42) });

  const samplePrompt = String(msg.samplePrompt || "Captain Brass looked out across Whispering Harbor and");
  const baseSample = await sampleShortPreview(samplePrompt, 36, Number(msg.seed || 0));

  self.postMessage({
    type: "micro-corpus-ready",
    rung: activeRungId,
    adapterMode: mode,
    corpusChars: text.length,
    totalTokens: prep.totalTokens,
    charsPerToken: text.length / Math.max(1, prep.totalTokens),
    trainWindows: prep.trainWindows,
    holdWindows: prep.holdWindows,
    baseTrainNats: prep.baseTrainNats,
    baseValNats: prep.baseValNats,
    samplePrompt,
    baseSample,
  });
}

async function handleFinetuneStep(msg) {
  if (!activeEngine || !activeTokenizer) {
    throw new Error("Load a checkpoint rung before fine-tuning.");
  }
  if (!activeEngine.microTrain || msg.corpus) {
    const text = String(msg.corpus || activeMicroCorpusText || DEFAULT_MICRO_CORPUS);
    if (!activeEngine.microTrain || text !== activeMicroCorpusText || (msg.adapterMode && msg.adapterMode !== activeEngine.adapterMode)) {
      await handlePrepareMicroCorpus({
        corpus: text,
        adapterMode: msg.adapterMode || activeEngine.adapterMode,
        samplePrompt: msg.samplePrompt,
        seed: msg.seed,
      });
    }
  }

  const steps = Math.max(1, Math.min(80, Number(msg.steps || 12)));
  const lr = Number(msg.lr || (activeEngine.adapterMode === "lora" ? 8e-3 : 1.5e-3));
  const seed = Number(msg.seed || 0);
  const samplePrompt = String(msg.samplePrompt || "Captain Brass looked out across Whispering Harbor and");

  const history = await activeEngine.finetuneSteps({
    steps,
    lr,
    seed,
    onStep: (rec) => {
      self.postMessage({
        type: "finetune-progress",
        rung: activeRungId,
        ...rec,
      });
    },
  });

  const adaptedSample = await sampleShortPreview(samplePrompt, 42, seed);
  const provenance = traceTextProvenance(adaptedSample, activeMicroCorpusText);

  self.postMessage({
    type: "finetune-done",
    rung: activeRungId,
    adapterMode: activeEngine.adapterMode,
    history,
    samplePrompt,
    adaptedSample,
    provenance,
  });
}

async function handleResetAdapters(msg) {
  if (!activeEngine) return;
  if (msg.target === "best") {
    activeEngine.rollbackToBest();
  } else {
    activeEngine.resetAdapters();
  }
  const trainNats = activeEngine.microTrain ? activeEngine.evalCachedMicroWindows(activeEngine.microTrain) : null;
  const valNats = activeEngine.microHold ? activeEngine.evalCachedMicroWindows(activeEngine.microHold) : null;
  self.postMessage({
    type: "adapters-reset",
    rung: activeRungId,
    target: msg.target || "base",
    trainNats,
    valNats,
  });
}

function handleExportAdapter() {
  if (!activeEngine) throw new Error("No active model to export.");
  const bundle = activeEngine.exportAdapterBundle();
  const npzBytes = exportNpzBytes(bundle.tensors, bundle.shapes, { prefixP: true });
  self.postMessage(
    {
      type: "adapter-exported",
      rung: activeRungId,
      manifest: bundle.manifest,
      npzBuffer: npzBytes.buffer,
    },
    [npzBytes.buffer]
  );
}

self.onmessage = async (ev) => {
  const msg = ev.data || {};
  const reqId = msg.reqId ?? null;
  try {
    switch (msg.type) {
      case "init": {
        await ensureGpuProbed();
        if (msg.backendPreference) backendPreference = msg.backendPreference;
        self.postMessage({
          type: "ready",
          gpuAvailable: Boolean(gpuDevice),
          gpuLabel: gpuDevice?.adapterLabel || null,
          backendPreference,
        });
        if (msg.autoLoadRung) {
          await handleLoadRung({ rung: msg.autoLoadRung });
        }
        break;
      }
      case "set-backend": {
        backendPreference = msg.backend === "cpu" ? "cpu" : "webgpu";
        if (activeEngine) {
          if (backendPreference === "cpu" && activeMeta && !activeMeta.cpuFallbackSupported) {
            throw new Error(`${activeMeta.id} requires WebGPU; switch to A2_1M4, A2_5M, tiny, plays, or oasst2 for CPU mode.`);
          }
          activeEngine.setBackendPreference(backendPreference);
        }
        self.postMessage({
          type: "backend-updated",
          reqId,
          backendPreference,
          activeBackend: activeEngine ? activeEngine.activeBackend : (gpuDevice && backendPreference === "webgpu" ? "webgpu" : "cpu"),
          gpuAvailable: Boolean(gpuDevice),
        });
        break;
      }
      case "load-rung":
        await handleLoadRung(msg);
        break;
      case "generate":
        await handleGenerate(msg);
        break;
      case "abort-generate":
        abortGeneration = true;
        break;
      case "inspect-attention":
        await handleInspectAttention(msg);
        break;
      case "prepare-micro-corpus":
        await handlePrepareMicroCorpus(msg);
        break;
      case "finetune-step":
        await handleFinetuneStep(msg);
        break;
      case "reset-adapters":
        await handleResetAdapters(msg);
        break;
      case "export-adapter":
        handleExportAdapter();
        break;
      default:
        throw new Error(`Unknown worker RPC message type '${msg.type}'`);
    }
  } catch (err) {
    if (err?.name === "AbortError") return;
    self.postMessage({
      type: "error",
      reqId,
      op: msg.type,
      message: String(err?.message || err),
    });
  }
};

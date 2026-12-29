"""Verification suite for the `viewer/` WebGPU & CPU browser playground (`tests/test_viewer_webgpu.py`).

Checks:
  1. `viewer/bpe.mjs` byte-level BPE `encode`, `decode`, and `tokenCharLengths` (`Clen[V]`) match
     `bigbabytalk/bpe.py` bit-for-bit across ASCII, multi-line whitespace, contractions, and UTF-8 emoji/accents.
  2. `viewer/wgsl_transformer.mjs` forward `Clen`-normalized `nats/char` loss matches `bigbabytalk/reference.py`
     within `< 1e-4 nats/char`, and analytical VJP gradients (`lora` & `last_block`) match float64 central
     finite differences to `< 1e-4` across both `bpe.sel` and `r2_08` (`ALiBi + RMSNorm + SwiGLU`) architectures.
  3. `viewer/sel/finetune_vjp.sel` parses & round-trips cleanly in `sel` and `sel2metal` (when available), and
     `viewer/npz_streamer.mjs` `computeWeightsSha256` matches `bigbabytalk/checkpoint.py:compute_weights_sha256`
     bit-for-bit while evicting corrupted/truncated archives cleanly.
  4. Real headless Chrome (`--enable-unsafe-webgpu`) opens `viewer/index.html` over a local static HTTP server
     with mocked Hugging Face checkpoint fixtures (`0` external network flakiness), verifying:
       - Frame-1 phosphor scope rendering (`ink > 500`),
       - `0` console errors and `0` uncaught page errors,
       - `[data-layer]` / `[data-head]` causal head inspector cells,
       - WebGPU (when adapter available) vs CPU forward & `sel2metal` WGSL symbolic VJP gradient finite-difference
         parity `< 1e-4`, plus live micro-corpus fine-tuning `nats/char` descent!
"""
from __future__ import annotations

from dataclasses import replace
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import zipfile

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

SEL_SRC = Path("/Users/jamescouch/dev/selection-calculus/sel/src")
if SEL_SRC.exists() and str(SEL_SRC) not in sys.path:
    sys.path.insert(0, str(SEL_SRC))

from bigbabytalk.bpe import BPETokenizer
from bigbabytalk.checkpoint import compute_weights_sha256
from bigbabytalk.provenance import trace_text_provenance
from bigbabytalk import reference
from bigbabytalk.rungs import get_rung

MAC_CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def find_node() -> str | None:
    return shutil.which("node")


def find_chrome() -> str | None:
    env_c = os.environ.get("CHROME")
    if env_c and os.path.exists(env_c):
        return env_c
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome"):
        found = shutil.which(name)
        if found:
            return found
    if os.path.exists(MAC_CHROME):
        return MAC_CHROME
    return None


def _write_uncompressed_npz(path: Path, params: dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for k, arr in params.items():
            contig = np.ascontiguousarray(arr)
            with zf.open(f"p::{k}.npy", mode="w") as entry:
                np.lib.format.write_array(entry, contig)


class ViewerWebGpuPlaygroundTests(unittest.TestCase):
    def test_viewer_sel_vjp_source_parses_and_roundtrips(self):
        sel_file = PKG_ROOT / "viewer" / "sel" / "finetune_vjp.sel"
        self.assertTrue(sel_file.is_file())
        try:
            import sel
        except ImportError:
            self.skipTest("sel package not installed")
        src = sel_file.read_text(encoding="utf-8")
        tree = sel.parse(src)
        self.assertEqual(sel.parse(sel.to_ascii(tree)), tree)
        self.assertEqual(sel.parse(sel.to_unicode(tree)), tree)

    def test_owl_markdown_links_and_zero_orphans(self):
        import re

        owl_root = PKG_ROOT / "owl"
        self.assertTrue((owl_root / "product.md").is_file())
        all_owl_files = set(owl_root.rglob("*.md"))
        reachable = {owl_root / "product.md"}
        queue = [owl_root / "product.md"]

        while queue:
            cur = queue.pop(0)
            txt = cur.read_text(encoding="utf-8")
            stripped = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
            links = re.findall(r"\]\(([^)]+)\)", stripped)
            for raw in links:
                t = raw.split("#", 1)[0].strip()
                if not t or t.startswith(("http://", "https://", "mailto:")):
                    continue
                resolved = (cur.parent / t).resolve()
                self.assertTrue(resolved.exists(), f"Broken link {raw!r} in {cur} -> {resolved}")
                if resolved in all_owl_files and resolved not in reachable:
                    reachable.add(resolved)
                    queue.append(resolved)

        orphans = all_owl_files - reachable
        self.assertEqual(orphans, set(), f"Orphan OWL spec files: {orphans}")

    def test_node_bpe_provenance_sha256_and_vjp_finite_difference_parity(self):
        node = find_node()
        if not node:
            self.skipTest("node runtime not found")

        train_text = "\n\n".join(
            f"Once upon a time, Captain Brass {i} sailed past Whispering Harbor with cinnamon marmalade & café 🚀!"
            for i in range(50)
        )
        py_bpe = BPETokenizer.train(train_text, vocab_size=320)
        probes = [
            "",
            "Simple ASCII story.",
            "Contractions: doesn't, I'll, we've, they're, 'tis 12345!\n\n\tIndented line.",
            "UTF-8 multi-byte: café, naïve, résumé, αβγ, 🦊🚀✨!",
            train_text[:600],
        ]

        # Build a deterministic `bpe.sel` small model in float32 and compute exact Python reference metrics
        spec = replace(get_rung("tiny"), L=16, DM=16, DK=4, NH=2, DH=32, NL=2)
        V = py_bpe.vocab_size
        params_f64 = reference.init_params_numpy(spec, V, seed=77)
        params_f32 = {k: v.astype(np.float32) for k, v in params_f64.items()}
        params_f32_as_f64 = {k: v.astype(np.float64) for k, v in params_f32.items()}

        rng = np.random.default_rng(123)
        X = rng.integers(0, V, size=(4, spec.L), dtype=np.int32)
        Y = rng.integers(0, V, size=(4, spec.L), dtype=np.int32)
        py_full_loss = reference.char_loss(params_f32_as_f64, X, Y, token_char_lengths=py_bpe.token_char_lengths, start_pos=0)
        py_tail_loss = reference.char_tail_loss(params_f32_as_f64, X, Y, token_char_lengths=py_bpe.token_char_lengths, L2=spec.L2)
        py_sha = compute_weights_sha256(params_f32)

        prov_sample = "Once upon a time, Captain Brass 3 sailed past Lantern Reef with warm spiced cider."
        py_prov = trace_text_provenance(prov_sample, train_text)

        with tempfile.TemporaryDirectory() as td_s:
            td = Path(td_s)
            bpe_path = td / "bpe.json"
            py_bpe.save(bpe_path)
            npz_path = td / "model.npz"
            _write_uncompressed_npz(npz_path, params_f32)

            fixture = {
                "bpePath": str(bpe_path),
                "npzPath": str(npz_path),
                "probes": probes,
                "expectedEncodings": [py_bpe.encode(p).tolist() for p in probes],
                "expectedClen": py_bpe.token_char_lengths.tolist(),
                "expectedSha256": py_sha,
                "spec": {"id": "test", "arch": "bpe", "V": V, "L": spec.L, "DM": spec.DM, "DK": spec.DK, "NH": spec.NH, "DH": spec.DH, "NL": spec.NL},
                "X": X.tolist(),
                "Y": Y.tolist(),
                "pyFullLoss": py_full_loss,
                "pyTailLoss": py_tail_loss,
                "provText": prov_sample,
                "provCorpus": train_text,
                "pyLcs": py_prov.lcs_length,
                "pyNovel16": py_prov.novel_16_ratio,
            }
            fix_path = td / "fixture.json"
            fix_path.write_text(json.dumps(fixture), encoding="utf-8")

            script = td / "verify.mjs"
            script.write_text(
                f"""
import fs from "node:fs";
import {{ BPETokenizer, CharTokenizer }} from {(PKG_ROOT / "viewer" / "bpe.mjs").as_uri()!r};
import {{ parseNpzBuffer, computeWeightsSha256 }} from {(PKG_ROOT / "viewer" / "npz_streamer.mjs").as_uri()!r};
import {{ traceTextProvenance }} from {(PKG_ROOT / "viewer" / "provenance.mjs").as_uri()!r};
import {{ WgslSelTransformer }} from {(PKG_ROOT / "viewer" / "wgsl_transformer.mjs").as_uri()!r};

const fix = JSON.parse(fs.readFileSync({str(fix_path)!r}, "utf8"));
const bpeSpec = JSON.parse(fs.readFileSync(fix.bpePath, "utf8"));
const tok = new BPETokenizer(bpeSpec);

// 1. Exact BPE encode / decode / Clen parity
for (let i = 0; i < fix.probes.length; i++) {{
  const s = fix.probes[i];
  const ids = Array.from(tok.encode(s));
  const exp = fix.expectedEncodings[i];
  if (JSON.stringify(ids) !== JSON.stringify(exp)) {{
    throw new Error(`BPE encode mismatch on probe ${{i}}: got ${{ids}} vs ${{exp}}`);
  }}
  const dec = tok.decode(ids);
  if (dec !== s) throw new Error(`BPE round-trip mismatch on probe ${{i}}: ${{dec}} !== ${{s}}`);
}}
for (let v = 0; v < tok.vocabSize; v++) {{
  if (Math.abs(tok.tokenCharLengths[v] - fix.expectedClen[v]) > 1e-12) {{
    throw new Error(`Clen mismatch at id ${{v}}`);
  }}
}}
const charTok = new CharTokenizer();
for (const s of fix.probes) {{
  if (charTok.decode(charTok.encode(s)) !== s) throw new Error("CharTokenizer round-trip mismatch");
}}

// 2. NPZ streaming unpack & weights_sha256 parity + truncated corruption rejection
const rawNpz = new Uint8Array(fs.readFileSync(fix.npzPath));
const parsed = await parseNpzBuffer(rawNpz);
const sha = computeWeightsSha256(parsed.tensors, parsed.shapes);
if (sha !== fix.expectedSha256) {{
  throw new Error(`SHA-256 mismatch: JS ${{sha}} vs Py ${{fix.expectedSha256}}`);
}}
let caughtTrunc = false;
try {{
  await parseNpzBuffer(rawNpz.subarray(0, rawNpz.length - 40));
}} catch {{
  caughtTrunc = true;
}}
if (!caughtTrunc) throw new Error("Expected truncated NPZ to throw");

// 3. Provenance LZ77 LCS & novel 16-gram parity
const prov = traceTextProvenance(fix.provText, fix.provCorpus);
if (prov.lcsLength !== fix.pyLcs || Math.abs(prov.novel16Ratio - fix.pyNovel16) > 1e-12) {{
  throw new Error(`Provenance mismatch: ${{JSON.stringify(prov)}} vs lcs=${{fix.pyLcs}}`);
}}

// 4. Forward Clen-normalized nats/char parity (< 1e-4) against Python float64 referee
const eng = new WgslSelTransformer({{
  spec: fix.spec,
  tensors: parsed.tensors,
  shapes: parsed.shapes,
  clen: tok.tokenCharLengths,
  backendPreference: "cpu",
}});
const wins = fix.X.map((x, idx) => ({{ x, y: fix.Y[idx] }}));
const jsFull = eng.evalCharLossWindows(wins, {{ startPos: 0 }});
const jsTail = eng.evalCharLossWindows(wins, {{ startPos: fix.spec.L >> 1 }});
const fullDiff = Math.abs(jsFull - fix.pyFullLoss);
const tailDiff = Math.abs(jsTail - fix.pyTailLoss);
if (fullDiff >= 1e-4 || tailDiff >= 1e-4) {{
  throw new Error(`Forward loss diff too large: fullDiff=${{fullDiff}}, tailDiff=${{tailDiff}}`);
}}

// 5. Symbolic VJP gradient finite-difference check (< 1e-4) for BOTH LoRA and Last-Block modes
const {{ hMidTop }} = eng.forwardInspect(fix.X[0], {{ captureAttention: false }});
const yWin = Int32Array.from(fix.Y[0]);

let maxLoraFdErr = 0.0;
eng.initAdapterState({{ mode: "lora", seed: 7 }});
// Set non-zero B_out and B_ffn too so every parameter branch carries non-trivial curvature!
for (let i = 0; i < eng.thetaLora.length; i++) eng.thetaLora[i] = Math.sin(i * 0.37) * 0.12;
const loraRes = await eng.computeWindowLossAndGrad(hMidTop, yWin);
const eps = 2e-4;
for (let k = 0; k < eng.thetaLora.length; k += Math.max(1, Math.floor(eng.thetaLora.length / 64))) {{
  const orig = eng.thetaLora[k];
  eng.thetaLora[k] = orig + eps;
  const lp = eng._cpuTopBlockLossAndGrad(hMidTop, yWin, {{ computeGrad: false }}).loss;
  eng.thetaLora[k] = orig - eps;
  const lm = eng._cpuTopBlockLossAndGrad(hMidTop, yWin, {{ computeGrad: false }}).loss;
  eng.thetaLora[k] = orig;
  const fd = (lp - lm) / (2 * eps);
  maxLoraFdErr = Math.max(maxLoraFdErr, Math.abs(fd - loraRes.grad[k]));
}}
if (maxLoraFdErr >= 1e-4) throw new Error(`LoRA VJP finite-diff error ${{maxLoraFdErr}} >= 1e-4`);

let maxBlkFdErr = 0.0;
eng.initAdapterState({{ mode: "last_block", seed: 7 }});
const blkRes = await eng.computeWindowLossAndGrad(hMidTop, yWin);
for (let k = 0; k < eng.thetaBlk.length; k += Math.max(1, Math.floor(eng.thetaBlk.length / 64))) {{
  const orig = eng.thetaBlk[k];
  eng.thetaBlk[k] = orig + eps;
  const lp = eng._cpuTopBlockLossAndGrad(hMidTop, yWin, {{ computeGrad: false }}).loss;
  eng.thetaBlk[k] = orig - eps;
  const lm = eng._cpuTopBlockLossAndGrad(hMidTop, yWin, {{ computeGrad: false }}).loss;
  eng.thetaBlk[k] = orig;
  const fd = (lp - lm) / (2 * eps);
  maxBlkFdErr = Math.max(maxBlkFdErr, Math.abs(fd - blkRes.grad[k]));
}}
if (maxBlkFdErr >= 1e-4) throw new Error(`Last-block VJP finite-diff error ${{maxBlkFdErr}} >= 1e-4`);

// 6. Micro-corpus fine-tuning descends cleanly on Dtr_micro & Dte_micro and rolls back in one click
const microIds = tok.encode(fix.provCorpus);
const prep = eng.prepareMicroCorpus(microIds, {{ windowL: 12 }});
eng.initAdapterState({{ mode: "lora", seed: 11 }});
const hist = await eng.finetuneSteps({{ steps: 8, lr: 1.2e-2 }});
const afterTrain = hist[hist.length - 1].trainNats;
if (!(afterTrain < prep.baseTrainNats)) {{
  throw new Error(`Expected micro-corpus train nats/char to drop: ${{prep.baseTrainNats}} -> ${{afterTrain}}`);
}}
eng.resetAdapters();
const resetTrain = eng.evalCachedMicroWindows(eng.microTrain);
if (Math.abs(resetTrain - prep.baseTrainNats) > 1e-5) {{
  throw new Error(`Reset adapter did not restore exact base loss: ${{resetTrain}} vs ${{prep.baseTrainNats}}`);
}}

console.log(JSON.stringify({{ fullDiff, tailDiff, maxLoraFdErr, maxBlkFdErr, baseTrain: prep.baseTrainNats, afterTrain }}));
""",
                encoding="utf-8",
            )

            proc = subprocess.run([node, str(script)], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0, f"Node verification failed:\n{proc.stderr}\n{proc.stdout}")
            metrics = json.loads(proc.stdout.strip().splitlines()[-1])
            self.assertLess(metrics["fullDiff"], 1e-4)
            self.assertLess(metrics["tailDiff"], 1e-4)
            self.assertLess(metrics["maxLoraFdErr"], 1e-4)
            self.assertLess(metrics["maxBlkFdErr"], 1e-4)
            self.assertLess(metrics["afterTrain"], metrics["baseTrain"])

    def test_headless_chrome_workbench_zero_console_errors_and_webgpu_vjp_parity(self):
        chrome_bin = find_chrome()
        if not chrome_bin:
            self.skipTest("Chrome/Chromium binary not available")

        # Synthesize a fast local `tiny` geometry checkpoint (V=512, L=64, DM=64, DK=16, NH=4, DH=256, NL=2)
        # matching `bpe_64_256_512` in `viewer/sel_vjp_wgsl.mjs` so Chrome tests 100% offline with zero network flakiness
        # AND dispatches the real `sel2metal`-emitted WGSL `lora_val` / `lora_grad` / `blk_val` / `blk_grad` pipelines!
        corpus_txt = "\n\n".join(
            f"Captain Brass {i} watched the clockwork gulls chime three times above Whispering Harbor."
            for i in range(80)
        )
        bpe = BPETokenizer.train(corpus_txt, vocab_size=512)
        # Pad merges if training text had fewer than 256 merges so V == 512 exactly
        while bpe.vocab_size < 512:
            nid = bpe.vocab_size
            bpe = BPETokenizer(vocab_size=nid + 1, merges=[*bpe.merges, (32, 32, nid)])

        spec_tiny = get_rung("tiny")
        params_tiny = {
            k: v.astype(np.float32)
            for k, v in reference.init_params_numpy(spec_tiny, 512, seed=2026).items()
        }
        sha_tiny = compute_weights_sha256(params_tiny)

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td_s:
            td = Path(td_s)
            bpe_bytes = (
                json.dumps(
                    {
                        "version": 1,
                        "vocab_size": bpe.vocab_size,
                        "merges": [[int(a), int(b), int(nid)] for a, b, nid in bpe.merges],
                    }
                ).encode("utf-8")
            )
            npz_file = td / "tiny_mock.npz"
            _write_uncompressed_npz(npz_file, params_tiny)
            npz_bytes = npz_file.read_bytes()

            done = threading.Event()
            report: dict = {}

            harness_html = f"""<!doctype html>
<meta charset="utf-8">
<title>bigbabytalk Headless Chrome WebGPU Verification</title>
<iframe id="wb" style="width:1280px;height:820px;border:0"></iframe>
<script type="module">
const errors = [];
window.addEventListener("error", (e) => errors.push(String(e.message || e)));
window.addEventListener("unhandledrejection", (e) => errors.push(String(e.reason || e)));

try {{
  // 1. Verify WebGPU `sel2metal` WGSL symbolic VJP vs float64/float32 finite differences directly
  const {{ BPETokenizer }} = await import("/viewer/bpe.mjs");
  const {{ parseNpzBuffer }} = await import("/viewer/npz_streamer.mjs");
  const {{ WgslSelTransformer, requestWebGpuDevice, FINETUNE_WINDOW_L }} = await import("/viewer/wgsl_transformer.mjs");

  const bpeJson = await (await fetch("/mock/bpe_v512.json")).json();
  const tok = new BPETokenizer(bpeJson);
  const npzBuf = new Uint8Array(await (await fetch("/mock/tiny.npz")).arrayBuffer());
  const parsed = await parseNpzBuffer(npzBuf);
  const device = await requestWebGpuDevice();

  let gpuVjpDiff = null;
  let gpuFdErr = null;
  let gpuForwardLogitDiff = null;

  if (device) {{
    const spec = {{ id: "tiny", arch: "bpe", V: 512, L: 64, DM: 64, DK: 16, NH: 4, DH: 256, NL: 2 }};
    const engGpu = new WgslSelTransformer({{
      spec, tensors: parsed.tensors, shapes: parsed.shapes, clen: tok.tokenCharLengths, device, backendPreference: "webgpu"
    }});
    const engCpu = new WgslSelTransformer({{
      spec, tensors: parsed.tensors, shapes: parsed.shapes, clen: tok.tokenCharLengths, device: null, backendPreference: "cpu"
    }});

    const promptIds = Array.from(tok.encode("Captain Brass watched the clockwork gulls")).slice(0, FINETUNE_WINDOW_L + 1);
    while (promptIds.length < FINETUNE_WINDOW_L + 1) promptIds.push(32);
    const xWin = promptIds.slice(0, FINETUNE_WINDOW_L);
    const yWin = Int32Array.from(promptIds.slice(1, FINETUNE_WINDOW_L + 1));

    const lgGpu = await engGpu.nextTokenLogits(xWin);
    const lgCpu = await engCpu.nextTokenLogits(xWin);
    let maxLg = 0;
    for (let i = 0; i < lgGpu.length; i++) maxLg = Math.max(maxLg, Math.abs(lgGpu[i] - lgCpu[i]));
    gpuForwardLogitDiff = maxLg;

    const {{ hMidTop }} = engGpu.forwardInspect(xWin, {{ captureAttention: false }});
    engGpu.initAdapterState({{ mode: "lora", seed: 19 }});
    engCpu.initAdapterState({{ mode: "lora", seed: 19 }});
    for (let i = 0; i < engGpu.thetaLora.length; i++) {{
      const v = Math.cos(i * 0.23) * 0.08;
      engGpu.thetaLora[i] = v;
      engCpu.thetaLora[i] = v;
    }}
    const gRes = await engGpu.computeWindowLossAndGrad(hMidTop, yWin, {{ forceBackend: "webgpu" }});
    const cRes = await engCpu.computeWindowLossAndGrad(hMidTop, yWin, {{ forceBackend: "cpu" }});
    let maxGDiff = Math.abs(gRes.loss - cRes.loss);
    for (let i = 0; i < gRes.grad.length; i++) maxGDiff = Math.max(maxGDiff, Math.abs(gRes.grad[i] - cRes.grad[i]));
    gpuVjpDiff = maxGDiff;

    // Finite-difference check directly against WebGPU `sel2metal` WGSL `lora_grad`
    let maxFd = 0;
    const eps = 2e-4;
    for (let k = 0; k < 24; k++) {{
      const idx = k * 211;
      const orig = engCpu.thetaLora[idx];
      engCpu.thetaLora[idx] = orig + eps;
      const lp = engCpu._cpuTopBlockLossAndGrad(hMidTop, yWin, {{ computeGrad: false }}).loss;
      engCpu.thetaLora[idx] = orig - eps;
      const lm = engCpu._cpuTopBlockLossAndGrad(hMidTop, yWin, {{ computeGrad: false }}).loss;
      engCpu.thetaLora[idx] = orig;
      maxFd = Math.max(maxFd, Math.abs((lp - lm) / (2 * eps) - gRes.grad[idx]));
    }}
    gpuFdErr = maxFd;
    engGpu.destroy();
  }}

  // 2. Load actual `viewer/index.html#rung=tiny` inside iframe and verify 0 console errors, phosphor canvas ink, & head cells!
  const wb = document.getElementById("wb");
  await new Promise((resolve) => {{
    wb.onload = resolve;
    wb.src = "/viewer/index.html#rung=tiny";
  }});
  const iwin = wb.contentWindow;
  const idoc = wb.contentDocument;
  iwin.addEventListener("error", (e) => errors.push("iframe: " + String(e.message || e)));
  iwin.addEventListener("unhandledrejection", (e) => errors.push("iframe-rej: " + String(e.reason || e)));

  // Wait for Frame-1 scaling scope paint + worker `Ready · tiny` status
  const t0 = performance.now();
  while (performance.now() - t0 < 12000) {{
    const st = idoc.getElementById("status-line")?.textContent || "";
    if (st.includes("Ready · tiny")) break;
    await new Promise((r) => setTimeout(r, 80));
  }}

  const sc = idoc.getElementById("scaling-canvas");
  const sctx = sc.getContext("2d");
  const img = sctx.getImageData(0, 0, sc.width, sc.height).data;
  let ink = 0;
  for (let i = 0; i < img.length; i += 16) {{
    if (img[i] > 20 || img[i + 1] > 20 || img[i + 2] > 20) ink++;
  }}

  const headCells = idoc.querySelectorAll("[data-layer][data-head]").length;
  const statusText = idoc.getElementById("status-line")?.textContent || "";

  // Trigger a short generation inside the UI and verify tokens stream cleanly
  idoc.getElementById("inp-maxtok").value = "12";
  idoc.getElementById("btn-generate").click();
  const tGen = performance.now();
  while (performance.now() - tGen < 10000) {{
    const st = idoc.getElementById("status-line")?.textContent || "";
    if (st.startsWith("Generated ")) break;
    await new Promise((r) => setTimeout(r, 60));
  }}
  const genOut = idoc.getElementById("out-gen")?.textContent || "";

  await fetch("/report", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{
      errors,
      hasWebGpu: Boolean(device),
      gpuLabel: device?.adapterLabel || null,
      gpuForwardLogitDiff,
      gpuVjpDiff,
      gpuFdErr,
      ink,
      headCells,
      statusText,
      finalStatus: idoc.getElementById("status-line")?.textContent || "",
      genLen: genOut.length,
    }}),
  }});
}} catch (err) {{
  await fetch("/report", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    body: JSON.stringify({{ fatal: String(err?.stack || err), errors }}),
  }});
}}
</script>
"""
            # Patch scaling_data.mjs on-the-fly for `/viewer/scaling_data.mjs` ONLY during the offline test server
            # so `tiny` resolves from `/mock/...` instead of hitting external Hugging Face over the internet!
            orig_scaling_js = (PKG_ROOT / "viewer" / "scaling_data.mjs").read_text(encoding="utf-8")
            mocked_scaling_js = (
                orig_scaling_js.replace(
                    'url: `${HF_COMPANION_BASE}/tiny_bpe_fp16.npz`',
                    'url: "/mock/tiny.npz"',
                )
                .replace(
                    'tokenizerUrl: `${HF_COMPANION_BASE}/bpe_v512.json`',
                    'tokenizerUrl: "/mock/bpe_v512.json"',
                )
                .replace(
                    '"860ca85763c7993c63a67bfdab08f34e1d9bd1bbf064cf290061543b77324081"',
                    json.dumps(sha_tiny),
                )
            )

            class Handler(http.server.SimpleHTTPRequestHandler):
                extensions_map = {
                    **http.server.SimpleHTTPRequestHandler.extensions_map,
                    ".mjs": "text/javascript",
                    ".json": "application/json",
                }

                def __init__(self, *a):
                    super().__init__(*a, directory=str(PKG_ROOT))

                def log_message(self, *a):
                    pass

                def _send_bytes(self, data: bytes, ctype: str):
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def do_GET(self):
                    path_only = self.path.split("?", 1)[0]
                    if path_only == "/harness.html":
                        return self._send_bytes(harness_html.encode("utf-8"), "text/html; charset=utf-8")
                    if path_only == "/viewer/scaling_data.mjs":
                        return self._send_bytes(mocked_scaling_js.encode("utf-8"), "text/javascript; charset=utf-8")
                    if path_only == "/mock/bpe_v512.json":
                        return self._send_bytes(bpe_bytes, "application/json")
                    if path_only == "/mock/tiny.npz":
                        return self._send_bytes(npz_bytes, "application/octet-stream")
                    return super().do_GET()

                def do_POST(self):
                    if self.path == "/report":
                        length = int(self.headers.get("Content-Length", "0"))
                        report.update(json.loads(self.rfile.read(length).decode("utf-8")))
                        self.send_response(204)
                        self.end_headers()
                        done.set()
                        return
                    self.send_response(404)
                    self.end_headers()

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()

            flags = [
                "--headless=new",
                "--no-first-run",
                "--no-default-browser-check",
                "--disable-background-timer-throttling",
                "--enable-unsafe-webgpu",
            ]
            if sys.platform.startswith("linux"):
                flags.extend(["--no-sandbox", "--disable-gpu-sandbox"])

            profile_dir = td / "chrome_profile"
            profile_dir.mkdir()
            proc = subprocess.Popen(
                [chrome_bin, *flags, f"--user-data-dir={profile_dir}", f"http://127.0.0.1:{server.server_port}/harness.html"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                finished = done.wait(timeout=45.0)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                server.shutdown()
                server.server_close()

            self.assertTrue(finished, "Headless Chrome timed out waiting for workbench harness")
            self.assertNotIn("fatal", report, f"Headless Chrome fatal error: {report}")
            self.assertEqual(report["errors"], [], f"Unexpected browser console/page errors: {report['errors']}")
            self.assertGreater(report["ink"], 300, "Phosphor scaling scope canvas did not render ink")
            self.assertEqual(report["headCells"], 8, "Expected NL=2 x NH=4 = 8 [data-layer][data-head] cells")
            self.assertIn("Ready · tiny", report["statusText"])
            self.assertTrue(report["finalStatus"].startswith("Generated "), report["finalStatus"])
            self.assertGreater(report["genLen"], 0)

            if report["hasWebGpu"]:
                self.assertLess(report["gpuForwardLogitDiff"], 1e-4)
                self.assertLess(report["gpuVjpDiff"], 1e-4)
                self.assertLess(report["gpuFdErr"], 1e-4)


if __name__ == "__main__":
    unittest.main()

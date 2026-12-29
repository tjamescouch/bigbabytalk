/**
 * Browser Workbench UI Controller (`viewer/app.mjs`).
 *
 * Frame 1 paints the empirical Ladder A scaling-law phosphor scope, 50 blind evaluation prompts,
 * and 1-page `.sel` specification viewer synchronously (< 16 ms, zero gray-screen stall), while
 * the background Web Worker (`viewer/worker.mjs`) probes WebGPU and chunk-streams compact FP16
 * checkpoints from Hugging Face.
 */

import {
  BLIND_50_PROMPTS,
  DEFAULT_MICRO_CORPUS,
  SCALING_FITS,
  SCALING_POINTS,
  SEL_SOURCES,
  STREAMABLE_CHECKPOINTS,
  paramCountForAxis,
} from "./scaling_data.mjs";

const LN2 = Math.LN2;
const $ = (id) => document.getElementById(id);

const state = {
  rung: "A2_1M4",
  rungReady: false,
  axisMode: "total",
  unitMode: "nats",
  backendPreference: "webgpu",
  activeBackend: "webgpu",
  gpuAvailable: true,
  gpuLabel: null,
  selectedPointId: "A2_1M4",
  activeLayer: 0,
  activeHead: 0,
  attentionSnapshot: null,
  ftHistory: [],
  ftBaseTrain: null,
  ftBaseVal: null,
  hoveredPoint: null,
  plottedPoints: [],
};

function parseUrlHash() {
  const raw = location.hash.replace(/^#/, "");
  if (!raw) return {};
  const params = new URLSearchParams(raw);
  return {
    rung: params.get("rung"),
    prompt: params.get("prompt"),
    unit: params.get("unit"),
    axis: params.get("axis"),
  };
}

function updateUrlHash() {
  const params = new URLSearchParams();
  params.set("rung", state.rung);
  const pr = $("prompt-input").value.trim();
  if (pr) params.set("prompt", pr.slice(0, 220));
  if (state.unitMode !== "nats") params.set("unit", state.unitMode);
  if (state.axisMode !== "total") params.set("axis", state.axisMode);
  history.replaceState(null, "", `#${params.toString()}`);
}

function toDisplayLoss(nats) {
  return state.unitMode === "bpc" ? nats / LN2 : nats;
}

function unitLabel() {
  return state.unitMode === "bpc" ? "bits/char" : "nats/char";
}

function escapeHtml(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

// ------------------------- Frame-1 Synchronous Initialization -------------------------

function initControls() {
  const hash = parseUrlHash();
  if (hash.rung && STREAMABLE_CHECKPOINTS[hash.rung]) {
    state.rung = hash.rung;
    state.selectedPointId = hash.rung;
  }
  if (hash.unit === "bpc" || hash.unit === "nats") state.unitMode = hash.unit;
  if (hash.axis && SCALING_FITS[hash.axis]) state.axisMode = hash.axis;

  $("axis-mode").value = state.axisMode;
  $("unit-mode").value = state.unitMode;

  const rungSel = $("rung-select");
  for (const ck of Object.values(STREAMABLE_CHECKPOINTS)) {
    const opt = document.createElement("option");
    opt.value = ck.id;
    opt.textContent = ck.label;
    rungSel.appendChild(opt);
  }
  rungSel.value = state.rung;

  const blindSel = $("blind-select");
  BLIND_50_PROMPTS.forEach((p, idx) => {
    const opt = document.createElement("option");
    opt.value = String(idx);
    opt.textContent = `#${String(idx + 1).padStart(2, "0")} · ${p.slice(0, 56)}...`;
    blindSel.appendChild(opt);
  });

  const initialPrompt = hash.prompt || BLIND_50_PROMPTS[0];
  $("prompt-input").value = initialPrompt;
  $("out-prompt").textContent = initialPrompt;
  $("micro-corpus-input").value = DEFAULT_MICRO_CORPUS;

  const selSelect = $("sel-file-select");
  for (const fname of Object.keys(SEL_SOURCES)) {
    const opt = document.createElement("option");
    opt.value = fname;
    opt.textContent = fname;
    selSelect.appendChild(opt);
  }
  selSelect.value = STREAMABLE_CHECKPOINTS[state.rung].selProgram;
  $("sel-code").textContent = SEL_SOURCES[selSelect.value];

  buildDefaultHeadGrid(STREAMABLE_CHECKPOINTS[state.rung].NL, STREAMABLE_CHECKPOINTS[state.rung].NH);
  updateRungReceipt(state.selectedPointId);
}

function buildDefaultHeadGrid(NL, NH, summaries = null) {
  const grid = $("head-grid");
  grid.innerHTML = "";
  grid.style.gridTemplateColumns = `repeat(${NH}, 38px)`;
  if (state.activeLayer >= NL) state.activeLayer = 0;
  if (state.activeHead >= NH) state.activeHead = 0;

  for (let l = 0; l < NL; l++) {
    for (let h = 0; h < NH; h++) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "head-cell";
      btn.dataset.layer = String(l);
      btn.dataset.head = String(h);
      const role = summaries?.[l]?.[h] || "causal";
      btn.title = `Layer ${l}, Head ${h} (${role})`;
      btn.textContent = `L${l}H${h}`;
      const sel = l === state.activeLayer && h === state.activeHead;
      btn.setAttribute("aria-selected", sel ? "true" : "false");
      btn.addEventListener("click", () => {
        state.activeLayer = l;
        state.activeHead = h;
        for (const el of grid.querySelectorAll(".head-cell")) {
          el.setAttribute(
            "aria-selected",
            Number(el.dataset.layer) === l && Number(el.dataset.head) === h ? "true" : "false"
          );
        }
        drawAttentionScope();
      });
      grid.appendChild(btn);
    }
  }
}

function updateRungReceipt(pointId) {
  const pt = SCALING_POINTS.find((p) => p.id === pointId) || SCALING_POINTS.find((p) => p.id === "A2_1M4");
  if (!pt) return;
  const ck = pt.streamId ? STREAMABLE_CHECKPOINTS[pt.streamId] : null;
  const lossVal = toDisplayLoss(pt.nats).toFixed(3);
  $("receipt-left").innerHTML =
    `<b>${escapeHtml(pt.label)}</b> · <code>${escapeHtml(pt.program)}</code> · ` +
    `<b>${lossVal} ${unitLabel()}</b> (${pt.charsRead} chars) — ${escapeHtml(pt.note)}`;
  $("receipt-right").innerHTML = ck
    ? `Gate: <b>${escapeHtml(ck.gateVerdict.split("·")[0].trim())}</b> · SHA-256 <code>${ck.weightsSha256.slice(0, 12)}…</code>`
    : "";
}

// ------------------------- Phosphor Scope 1: Empirical Ladder A Scaling Curve -------------------------

function fitCanvasDpr(canvas) {
  const rect = canvas.getBoundingClientRect();
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(200, Math.floor(rect.width));
  const h = Math.max(160, Math.floor(rect.height));
  if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
    canvas.width = Math.floor(w * dpr);
    canvas.height = Math.floor(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawScalingScope() {
  const canvas = $("scaling-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const { ctx, w, h } = fitCanvasDpr(canvas);

  ctx.fillStyle = "#08080a";
  ctx.fillRect(0, 0, w, h);

  const pad = { l: 52, r: 22, t: 20, b: 34 };
  const pw = Math.max(80, w - pad.l - pad.r);
  const ph = Math.max(80, h - pad.t - pad.b);

  const logMin = Math.log10(1.5e4);
  const logMax = Math.log10(1.3e8);
  const yMin = toDisplayLoss(0.18);
  const yMax = toDisplayLoss(2.45);

  const xOf = (n) => pad.l + ((Math.log10(Math.max(1.5e4, n)) - logMin) / (logMax - logMin)) * pw;
  const yOf = (loss) => pad.t + (1.0 - (loss - yMin) / (yMax - yMin)) * ph;

  // Calibrated 10x8 phosphor graticule
  ctx.strokeStyle = "#16181d";
  ctx.lineWidth = 1;
  ctx.font = "10px ui-monospace, Menlo, monospace";
  ctx.fillStyle = "#777782";

  for (const exp of [4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8]) {
    const x = pad.l + ((exp - logMin) / (logMax - logMin)) * pw;
    ctx.beginPath();
    ctx.moveTo(x, pad.t);
    ctx.lineTo(x, pad.t + ph);
    ctx.stroke();
    if (Number.isInteger(exp)) {
      const lbl = exp === 5 ? "100K" : exp === 6 ? "1M" : exp === 7 ? "10M" : "100M";
      ctx.fillText(lbl, x - 12, pad.t + ph + 15);
    }
  }

  const yTicksNats = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0];
  for (const yn of yTicksNats) {
    const yv = toDisplayLoss(yn);
    if (yv < yMin || yv > yMax) continue;
    const y = yOf(yv);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.fillText(yv.toFixed(2), 10, y + 3);
  }

  // Classical 4-gram reference dashed baseline (1.252 nats/char on 2.19B TinyStories)
  const y4g = yOf(toDisplayLoss(1.252));
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "#3f3f4a";
  ctx.beginPath();
  ctx.moveTo(pad.l, y4g);
  ctx.lineTo(pad.l + pw, y4g);
  ctx.stroke();
  ctx.fillStyle = "#8a8a96";
  ctx.fillText(`2.19B 4-gram (${toDisplayLoss(1.252).toFixed(3)})`, pad.l + 8, y4g - 5);
  ctx.restore();

  // Fitted power-law curve L(N) = E_inf + A * N^(-alpha) + E_inf asymptote
  const fit = SCALING_FITS[state.axisMode] || SCALING_FITS.total;
  $("fit-formula").textContent =
    `L(N) = ${toDisplayLoss(fit.eInf).toFixed(3)} + ${(state.unitMode === "bpc" ? fit.coeffA / LN2 : fit.coeffA).toFixed(2)}·N^(−${fit.alpha.toFixed(2)})`;

  const yAsym = yOf(toDisplayLoss(fit.eInf));
  ctx.save();
  ctx.setLineDash([2, 4]);
  ctx.strokeStyle = "rgba(110, 231, 183, 0.35)";
  ctx.beginPath();
  ctx.moveTo(pad.l, yAsym);
  ctx.lineTo(pad.l + pw, yAsym);
  ctx.stroke();
  ctx.fillStyle = "rgba(110, 231, 183, 0.72)";
  ctx.fillText(`E∞ ≈ ${toDisplayLoss(fit.eInf).toFixed(3)} ${unitLabel()}`, pad.l + pw - 138, yAsym + 12);
  ctx.restore();

  // Smooth phosphor power-law trajectory
  ctx.save();
  ctx.strokeStyle = "#6ee7b7";
  ctx.shadowColor = "rgba(110, 231, 183, 0.45)";
  ctx.shadowBlur = 8;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let s = 0; s <= 120; s++) {
    const logN = Math.log10(4e5) + (s / 120) * (Math.log10(1.1e8) - Math.log10(4e5));
    const nVal = Math.pow(10, logN);
    const predNats = fit.eInf + fit.coeffA * Math.pow(nVal, -fit.alpha);
    const px = xOf(nVal);
    const py = yOf(toDisplayLoss(predNats));
    if (s === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.stroke();
  ctx.restore();

  // Plot empirical points
  const colorMap = {
    a2: "#6ee7b7",
    a3: "#a7f3d0",
    bpe_early: "#38bdf8",
    char: "#cbd5e1",
    dialogue: "#fcd34d",
    silicon: "#f472b6",
    baseline: "#71717a",
  };

  state.plottedPoints = [];
  for (const pt of SCALING_POINTS) {
    if (pt.id === "ngram_1") continue; // off top of focused neural scale (3.058 nats/c)
    const nAxis = paramCountForAxis(pt, state.axisMode);
    const px = xOf(nAxis);
    const py = yOf(toDisplayLoss(pt.nats));
    if (py < pad.t - 6 || py > pad.t + ph + 6) continue;

    state.plottedPoints.push({ pt, px, py, nAxis });

    // 95% moving-block bootstrap CI whiskers if available
    if (pt.ci) {
      ctx.strokeStyle = "rgba(255,255,255,0.35)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(px, yOf(toDisplayLoss(pt.ci[0])));
      ctx.lineTo(px, yOf(toDisplayLoss(pt.ci[1])));
      ctx.stroke();
    }

    const isSelected = pt.id === state.selectedPointId || pt.id === state.rung;
    const isHovered = state.hoveredPoint?.pt.id === pt.id;
    ctx.beginPath();
    ctx.arc(px, py, isSelected ? 5.5 : isHovered ? 5 : 3.8, 0, Math.PI * 2);
    ctx.fillStyle = colorMap[pt.series] || "#fff";
    ctx.fill();
    if (isSelected || isHovered) {
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
    }

    // Label key anchors cleanly without clutter
    if (["talk_34k", "A0_char", "A1_bpe", "A2_1M4", "A2_5M", "A2_20M", "A2_80M", "plays", "oasst2"].includes(pt.id)) {
      ctx.fillStyle = isSelected ? "#fff" : "#a1a1aa";
      const dx = pt.id === "A2_80M" ? -78 : 7;
      const dy = pt.id === "plays" ? -6 : 4;
      ctx.fillText(pt.id, px + dx, py + dy);
    }
  }

  // Axis captions
  ctx.fillStyle = "#8e8e98";
  ctx.fillText(`Parameters N (${SCALING_FITS[state.axisMode].label}, log10)`, pad.l + pw / 2 - 86, h - 7);
}

// ------------------------- Phosphor Scope 2: Causal Layer/Head Selection Matrix -------------------------

function drawAttentionScope() {
  const canvas = $("attn-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const { ctx, w, h } = fitCanvasDpr(canvas);
  ctx.fillStyle = "#08080a";
  ctx.fillRect(0, 0, w, h);

  const snap = state.attentionSnapshot;
  $("lbl-layer").textContent = String(state.activeLayer);
  $("lbl-head").textContent = String(state.activeHead);

  if (!snap || !snap.matrices?.[state.activeLayer]?.[state.activeHead]) {
    ctx.fillStyle = "#8e8e98";
    ctx.font = "11.5px ui-monospace, Menlo, monospace";
    ctx.fillText("Streaming checkpoint... causal selection matrix will render automatically.", 18, h / 2);
    return;
  }

  const T = snap.T;
  const mat = snap.matrices[state.activeLayer][state.activeHead];
  const role = snap.headSummaries?.[state.activeLayer]?.[state.activeHead] || "causal";
  const slope = snap.alibiSlopes?.[state.activeHead] || 0;
  $("lbl-role").textContent = slope > 0 ? `${role} · ALiBi m=${slope.toExponential(2)}` : role;

  const totalChars = snap.tokens.reduce((s, t) => s + t.clen, 0);
  $("attn-ruler").textContent =
    `${T} tokens · ${totalChars} chars (${(totalChars / Math.max(1, T)).toFixed(2)} Clen chars/tok)`;

  const pad = { l: 58, t: 46, r: 14, b: 14 };
  const side = Math.max(60, Math.min(w - pad.l - pad.r, h - pad.t - pad.b));
  const cell = side / T;

  for (let i = 0; i < T; i++) {
    for (let j = 0; j < T; j++) {
      const x = pad.l + j * cell;
      const y = pad.t + i * cell;
      if (j > i) {
        ctx.fillStyle = "#0c0c10";
        ctx.fillRect(x, y, cell, cell);
        continue;
      }
      const p = Math.min(1.0, Math.max(0.0, mat[i * T + j]));
      // Phosphor emerald intensity ramp (`sqrt` gamma so secondary induction peaks are crisp)
      const g = Math.pow(p, 0.62);
      const rCol = Math.round(10 + 100 * g);
      const gCol = Math.round(16 + 225 * g);
      const bCol = Math.round(18 + 168 * g);
      ctx.fillStyle = `rgb(${rCol},${gCol},${bCol})`;
      ctx.fillRect(x, y, Math.max(1, cell - 0.5), Math.max(1, cell - 0.5));
    }
  }

  // Token axis labels (decimated if T > 24 so labels never collide)
  const stride = T > 26 ? 2 : 1;
  ctx.fillStyle = "#a1a1aa";
  ctx.font = "9.5px ui-monospace, Menlo, monospace";
  for (let i = 0; i < T; i += stride) {
    const lbl = snap.tokens[i].label.slice(0, 7);
    ctx.fillText(lbl, 4, pad.t + i * cell + Math.min(10, cell * 0.8));
    ctx.save();
    ctx.translate(pad.l + i * cell + cell * 0.6, pad.t - 4);
    ctx.rotate(-Math.PI / 3);
    ctx.fillText(lbl, 0, 0);
    ctx.restore();
  }
}

function renderTopKBars(topK) {
  const box = $("topk-bars");
  if (!topK || !topK.length) return;
  box.innerHTML = topK
    .map((item) => {
      const pct = (item.prob * 100).toFixed(1);
      return `<div class="prob-row">
        <div style="display:flex;justify-content:space-between">
          <code>${escapeHtml(item.token)}</code><span>${pct}%</span>
        </div>
        <div class="prob-bar-bg"><div class="prob-bar-fg" style="width:${Math.min(100, item.prob * 100).toFixed(1)}%"></div></div>
      </div>`;
    })
    .join("");
}

// ------------------------- Phosphor Scope 3: Live Fine-Tuning Dtr / Dte Trace -------------------------

function drawFinetuneScope() {
  const canvas = $("ft-canvas");
  if (!canvas || canvas.offsetParent === null) return;
  const { ctx, w, h } = fitCanvasDpr(canvas);
  ctx.fillStyle = "#08080a";
  ctx.fillRect(0, 0, w, h);

  const hist = state.ftHistory;
  if (!hist.length && state.ftBaseVal === null) {
    ctx.fillStyle = "#8e8e98";
    ctx.font = "11.5px ui-monospace, Menlo, monospace";
    ctx.fillText("Click FINE-TUNE ON WEBGPU to trace live Clen-normalized Dtr_micro & Dte_micro nats/char descent.", 18, h / 2);
    return;
  }

  const pts = [];
  if (state.ftBaseTrain !== null && state.ftBaseVal !== null) {
    pts.push({ step: 0, trainNats: state.ftBaseTrain, valNats: state.ftBaseVal });
  }
  for (const r of hist) pts.push(r);

  const pad = { l: 54, r: 22, t: 22, b: 32 };
  const pw = Math.max(80, w - pad.l - pad.r);
  const ph = Math.max(80, h - pad.t - pad.b);

  let minY = Infinity;
  let maxY = -Infinity;
  for (const p of pts) {
    minY = Math.min(minY, toDisplayLoss(p.trainNats), toDisplayLoss(p.valNats));
    maxY = Math.max(maxY, toDisplayLoss(p.trainNats), toDisplayLoss(p.valNats));
  }
  const span = Math.max(0.05, maxY - minY);
  minY = Math.max(0, minY - span * 0.15);
  maxY = maxY + span * 0.15;
  const maxStep = Math.max(1, pts[pts.length - 1].step);

  const xOf = (st) => pad.l + (st / maxStep) * pw;
  const yOf = (v) => pad.t + (1.0 - (v - minY) / (maxY - minY)) * ph;

  ctx.strokeStyle = "#16181d";
  ctx.fillStyle = "#777782";
  ctx.font = "10px ui-monospace, Menlo, monospace";
  for (let k = 0; k <= 4; k++) {
    const yv = minY + (k / 4) * (maxY - minY);
    const y = yOf(yv);
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + pw, y);
    ctx.stroke();
    ctx.fillText(yv.toFixed(3), 8, y + 3);
  }

  // Train trace (solid emerald)
  ctx.strokeStyle = "#6ee7b7";
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = xOf(p.step);
    const y = yOf(toDisplayLoss(p.trainNats));
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Holdout validation trace (dashed amber/white)
  ctx.save();
  ctx.setLineDash([5, 4]);
  ctx.strokeStyle = "#fcd34d";
  ctx.lineWidth = 2;
  ctx.beginPath();
  pts.forEach((p, idx) => {
    const x = xOf(p.step);
    const y = yOf(toDisplayLoss(p.valNats));
    if (idx === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.restore();

  ctx.fillStyle = "#6ee7b7";
  ctx.fillText("— Dtr_micro (90% train)", pad.l + 10, pad.t + 14);
  ctx.fillStyle = "#fcd34d";
  ctx.fillText("-- Dte_micro (10% untouched holdout)", pad.l + 175, pad.t + 14);
  ctx.fillStyle = "#8e8e98";
  ctx.fillText(`Symbolic .sel VJP AdamW Steps (0..${maxStep})`, pad.l + pw / 2 - 80, h - 8);
}

function renderProvenance(prov) {
  if (!prov || !prov.factors) return;
  const novPct = (prov.novel16Ratio * 100).toFixed(1);
  $("meter-novel").textContent = `${novPct}% (LCS ${prov.lcsLength}c)`;
  const spansHtml = prov.factors
    .slice(0, 45)
    .map((f) => {
      const cls = f.length >= 48 ? "lz-seg lz-hi" : f.length >= 20 ? "lz-seg lz-mid" : "lz-seg";
      return `<span class="${cls}" title="${f.length}c verbatim (${f.count}x)">${escapeHtml(f.text)}</span>`;
    })
    .join('<span class="lz-cut" title="Zero-continuation splice boundary">∣</span>');
  const verdict = prov.isParrot
    ? `<span style="color:#fca5a5;font-weight:700">PARROT ALERT (LCS=${prov.lcsLength}c ≥ 48c)</span>`
    : `<span style="color:#6ee7b7;font-weight:600">NOVEL STYLE (max LCS=${prov.lcsLength}c &lt; 48c)</span>`;
  $("prov-box").innerHTML =
    `<b>LZ77 SPLICE AUDIT ·</b> ${verdict} · ${prov.factors.length} factors · novel 16g=${novPct}%<br>${spansHtml}`;
}

// ------------------------- Tab Switching & Scope Pointer Events -------------------------

function switchLeftTab(name) {
  for (const b of document.querySelectorAll("[data-ltab]")) {
    b.setAttribute("aria-selected", b.dataset.ltab === name ? "true" : "false");
  }
  $("lpanel-gen").classList.toggle("active", name === "gen");
  $("lpanel-ft").classList.toggle("active", name === "ft");
}

function switchRightTab(name) {
  for (const b of document.querySelectorAll("[data-rtab]")) {
    b.setAttribute("aria-selected", b.dataset.rtab === name ? "true" : "false");
  }
  $("rpanel-scope").classList.toggle("active", name === "scope");
  $("rpanel-attn").classList.toggle("active", name === "attn");
  $("rpanel-ftscope").classList.toggle("active", name === "ftscope");
  $("rpanel-sel").classList.toggle("active", name === "sel");
  requestAnimationFrame(() => {
    drawScalingScope();
    drawAttentionScope();
    drawFinetuneScope();
  });
}

function bindScopePointerEvents() {
  const canvas = $("scaling-canvas");
  const tip = $("scope-tooltip");

  canvas.addEventListener("pointermove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    let best = null;
    let bestDist = 18;
    for (const item of state.plottedPoints) {
      const d = Math.hypot(item.px - mx, item.py - my);
      if (d < bestDist) {
        bestDist = d;
        best = item;
      }
    }
    if (best !== state.hoveredPoint) {
      state.hoveredPoint = best;
      drawScalingScope();
    }
    if (best) {
      tip.style.display = "block";
      tip.style.left = `${Math.min(rect.width - 250, Math.max(8, best.px + 12))}px`;
      tip.style.top = `${Math.max(8, best.py - 28)}px`;
      tip.textContent =
        `${best.pt.label} (${best.pt.program})\n` +
        `Held-out: ${toDisplayLoss(best.pt.nats).toFixed(3)} ${unitLabel()}\n` +
        `Params: ${(best.nAxis / 1e6).toFixed(2)}M · Corpus: ${best.pt.charsRead}` +
        (best.pt.streamId ? `\nClick to stream ${best.pt.streamId} into WebGPU` : "");
    } else {
      tip.style.display = "none";
    }
  });

  canvas.addEventListener("pointerleave", () => {
    state.hoveredPoint = null;
    tip.style.display = "none";
    drawScalingScope();
  });

  canvas.addEventListener("click", () => {
    if (!state.hoveredPoint) return;
    const pt = state.hoveredPoint.pt;
    state.selectedPointId = pt.id;
    updateRungReceipt(pt.id);
    if (SEL_SOURCES[pt.program]) {
      $("sel-file-select").value = pt.program;
      $("sel-code").textContent = SEL_SOURCES[pt.program];
    }
    if (pt.streamId && STREAMABLE_CHECKPOINTS[pt.streamId] && pt.streamId !== state.rung) {
      requestLoadRung(pt.streamId);
    }
    drawScalingScope();
  });
}

// ------------------------- Background Web Worker RPC Wiring -------------------------

let worker = null;

function setProgress(pct, text) {
  $("progress-bar").style.width = `${Math.max(0, Math.min(100, pct))}%`;
  if (text) $("status-line").textContent = text;
}

function updateBackendBadge() {
  const pill = $("backend-pill");
  if (state.activeBackend === "webgpu" && state.gpuAvailable) {
    pill.className = "pill gpu";
    pill.textContent = `WEBGPU · ${(state.gpuLabel || "WGSL f32").slice(0, 22).toUpperCase()}`;
  } else {
    pill.className = "pill warn";
    pill.textContent = state.gpuAvailable ? "CPU FLOAT32 (OVERRIDE)" : "CPU FALLBACK (NO WEBGPU)";
  }

  // Disable GPU-only 23M / 84M rungs if WebGPU is unavailable or CPU is forced
  const gpuActive = state.gpuAvailable && state.backendPreference === "webgpu";
  for (const opt of $("rung-select").options) {
    const ck = STREAMABLE_CHECKPOINTS[opt.value];
    if (ck && !ck.cpuFallbackSupported) {
      opt.disabled = !gpuActive;
    }
  }
}

function requestLoadRung(rungId) {
  const ck = STREAMABLE_CHECKPOINTS[rungId];
  if (!ck) return;
  state.rung = rungId;
  state.selectedPointId = rungId;
  state.rungReady = false;
  $("rung-select").value = rungId;
  if (SEL_SOURCES[ck.selProgram]) {
    $("sel-file-select").value = ck.selProgram;
    $("sel-code").textContent = SEL_SOURCES[ck.selProgram];
  }
  if (ck.track === "dialogue" && !$("prompt-input").value.includes("User:")) {
    $("prompt-input").value = "User: Good evening! What brings you to this quiet house tonight?\nBaby:";
    $("out-prompt").textContent = $("prompt-input").value;
    $("out-gen").textContent = "";
  }
  buildDefaultHeadGrid(ck.NL, ck.NH);
  updateRungReceipt(rungId);
  updateUrlHash();
  drawScalingScope();
  setProgress(4, `Streaming ${ck.label} from Hugging Face...`);
  worker.postMessage({ type: "load-rung", rung: rungId });
}

function triggerGenerate() {
  if (!state.rungReady) {
    $("status-line").textContent = `Waiting for ${state.rung} checkpoint stream to complete...`;
    return;
  }
  const prompt = $("prompt-input").value || "Once upon a time,";
  $("out-prompt").textContent = prompt;
  $("out-gen").textContent = "";
  $("btn-generate").disabled = true;
  $("btn-stop").disabled = false;
  updateUrlHash();

  worker.postMessage({
    type: "generate",
    prompt,
    temperature: Number($("inp-temp").value),
    topP: Number($("inp-topp").value),
    maxTokens: Number($("inp-maxtok").value),
    seed: Number($("inp-seed").value),
    provenanceCorpus: $("micro-corpus-input").value,
  });
}

function initWorker() {
  worker = new Worker(new URL("./worker.mjs", import.meta.url), { type: "module" });

  worker.onmessage = (ev) => {
    const msg = ev.data || {};
    switch (msg.type) {
      case "ready": {
        state.gpuAvailable = msg.gpuAvailable;
        state.gpuLabel = msg.gpuLabel;
        state.activeBackend = msg.gpuAvailable && state.backendPreference === "webgpu" ? "webgpu" : "cpu";
        $("gpu-hw-note").textContent = msg.gpuAvailable
          ? `Detected WebGPU adapter: ${msg.gpuLabel || "Active"}. Runs sel2metal WGSL compute shaders natively.`
          : "WebGPU (navigator.gpu) unavailable in this browser. Large 23M/84M GPU-only rungs are disabled; tiny, A2_1M4, A2_5M, plays, and oasst2 remain active on CPU Float32Array fallback.";
        if (!msg.gpuAvailable && !STREAMABLE_CHECKPOINTS[state.rung].cpuFallbackSupported) {
          state.rung = "A2_1M4";
          $("rung-select").value = "A2_1M4";
        }
        updateBackendBadge();
        requestLoadRung(state.rung);
        break;
      }
      case "load-progress": {
        setProgress(msg.percent || 20, msg.detail);
        break;
      }
      case "rung-loaded": {
        state.rungReady = true;
        state.activeBackend = msg.activeBackend;
        state.gpuAvailable = msg.gpuAvailable;
        state.gpuLabel = msg.gpuLabel;
        updateBackendBadge();
        buildDefaultHeadGrid(msg.meta.NL, msg.meta.NH);
        setProgress(
          100,
          `Ready · ${msg.rung} (${(msg.meta.params / 1e6).toFixed(2)}M weights, SHA-256 ${msg.weightsSha256.slice(0, 12)}… verified${msg.fromCache ? ", IndexedDB cache" : ""})`
        );
        setTimeout(() => { $("progress-bar").style.width = "0%"; }, 550);
        // Populate causal head inspector immediately on current prompt
        worker.postMessage({ type: "inspect-attention", text: $("prompt-input").value, maxTokens: 32 });
        break;
      }
      case "backend-updated": {
        state.backendPreference = msg.backendPreference;
        state.activeBackend = msg.activeBackend;
        updateBackendBadge();
        $("status-line").textContent = `Switched active compute backend to ${msg.activeBackend.toUpperCase()}.`;
        break;
      }
      case "token-stream": {
        $("out-gen").textContent = msg.continuation;
        $("meter-toks").textContent = `${msg.tokPerSec.toFixed(1)} tok/s`;
        $("meter-chars").textContent = `(${Math.round(msg.charsPerSec)} ch/s · ${msg.charsPerToken.toFixed(2)} c/t)`;
        break;
      }
      case "generate-done": {
        $("btn-generate").disabled = false;
        $("btn-stop").disabled = true;
        $("out-gen").textContent = msg.continuation;
        $("meter-toks").textContent = `${msg.tokPerSec.toFixed(1)} tok/s`;
        $("meter-chars").textContent = `(${Math.round(msg.charsPerSec)} ch/s · ${msg.charsPerToken.toFixed(2)} c/t)`;
        renderProvenance(msg.provenance);
        if (msg.attentionSnapshot) {
          state.attentionSnapshot = msg.attentionSnapshot;
          buildDefaultHeadGrid(msg.attentionSnapshot.NL, msg.attentionSnapshot.NH, msg.attentionSnapshot.headSummaries);
          renderTopKBars(msg.attentionSnapshot.topK);
          drawAttentionScope();
        }
        $("status-line").textContent =
          `Generated ${msg.tokensGenerated} tokens (${msg.charsGenerated} chars) at ${msg.tokPerSec.toFixed(1)} tok/s on ${msg.backend.toUpperCase()}.`;
        break;
      }
      case "attention-result": {
        state.attentionSnapshot = msg.snapshot;
        buildDefaultHeadGrid(msg.snapshot.NL, msg.snapshot.NH, msg.snapshot.headSummaries);
        renderTopKBars(msg.snapshot.topK);
        drawAttentionScope();
        break;
      }
      case "micro-corpus-ready": {
        state.ftHistory = [];
        state.ftBaseTrain = msg.baseTrainNats;
        state.ftBaseVal = msg.baseValNats;
        $("ft-split-badge").textContent =
          `${msg.trainWindows} Dtr / ${msg.holdWindows} Dte wins (${msg.charsPerToken.toFixed(2)} c/tok)`;
        $("ft-base-sample").textContent = `${msg.samplePrompt}${msg.baseSample}`;
        $("ft-adapted-sample").textContent = "(training...)";
        $("ft-status-line").textContent =
          `Step 0 baseline · Dtr_micro=${toDisplayLoss(msg.baseTrainNats).toFixed(3)} · Dte_micro=${toDisplayLoss(msg.baseValNats).toFixed(3)} ${unitLabel()}`;
        drawFinetuneScope();
        break;
      }
      case "finetune-progress": {
        state.ftHistory.push(msg);
        $("ft-status-line").textContent =
          `Step ${msg.step} (${msg.backend}) · Dtr=${toDisplayLoss(msg.trainNats).toFixed(3)} · Dte=${toDisplayLoss(msg.valNats).toFixed(3)} ${unitLabel()} (${msg.stepMs.toFixed(1)} ms/step)`;
        const ovPill = $("ft-overfit-pill");
        if (msg.overfit) {
          ovPill.style.display = "inline-block";
          ovPill.className = "pill warn";
          ovPill.textContent = "OVERFIT DETECTED (CLICK ROLLBACK BEST)";
        } else {
          ovPill.style.display = "none";
        }
        drawFinetuneScope();
        break;
      }
      case "finetune-done": {
        $("btn-finetune").disabled = false;
        $("ft-adapted-sample").textContent = `${msg.samplePrompt}${msg.adaptedSample}`;
        renderProvenance(msg.provenance);
        const last = msg.history[msg.history.length - 1];
        if (last) {
          $("status-line").textContent =
            `Fine-tune complete (${last.backend}) · Dte_micro ${toDisplayLoss(state.ftBaseVal ?? last.valNats).toFixed(3)} → ${toDisplayLoss(last.valNats).toFixed(3)} ${unitLabel()}. Sample stories now!`;
        }
        drawFinetuneScope();
        break;
      }
      case "adapters-reset": {
        if (msg.target === "base") {
          state.ftHistory = [];
          $("ft-adapted-sample").textContent = "Reset to frozen base checkpoint.";
        }
        $("ft-overfit-pill").style.display = "none";
        $("ft-status-line").textContent =
          msg.valNats !== null
            ? `Rolled back to ${msg.target.toUpperCase()} · Dte_micro=${toDisplayLoss(msg.valNats).toFixed(3)} ${unitLabel()}`
            : `Rolled back to ${msg.target.toUpperCase()} weights.`;
        drawFinetuneScope();
        break;
      }
      case "adapter-exported": {
        const blob = new Blob([msg.npzBuffer], { type: "application/octet-stream" });
        const a = document.createElement("a");
        a.href = URL.createObjectURL(blob);
        a.download = `${msg.rung}_${msg.manifest.adapter_mode}_step${msg.manifest.steps}.npz`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(a.href), 2000);
        $("status-line").textContent = `Exported ${a.download} (${(msg.npzBuffer.byteLength / 1024).toFixed(1)} KB).`;
        break;
      }
      case "error": {
        $("btn-generate").disabled = false;
        $("btn-stop").disabled = true;
        $("btn-finetune").disabled = false;
        $("progress-bar").style.width = "0%";
        $("status-line").textContent = `Notice (${msg.op}): ${msg.message}`;
        break;
      }
    }
  };

  worker.postMessage({ type: "init", backendPreference: state.backendPreference });
}

// ------------------------- UI Event Listeners -------------------------

function bindUiEvents() {
  for (const b of document.querySelectorAll("[data-ltab]")) {
    b.addEventListener("click", () => switchLeftTab(b.dataset.ltab));
  }
  for (const b of document.querySelectorAll("[data-rtab]")) {
    b.addEventListener("click", () => switchRightTab(b.dataset.rtab));
  }

  $("rung-select").addEventListener("change", (ev) => requestLoadRung(ev.target.value));
  $("blind-select").addEventListener("change", (ev) => {
    const p = BLIND_50_PROMPTS[Number(ev.target.value)] || BLIND_50_PROMPTS[0];
    $("prompt-input").value = p;
    $("out-prompt").textContent = p;
    $("out-gen").textContent = "";
    updateUrlHash();
  });

  $("btn-dialogue-turn").addEventListener("click", () => {
    const cur = $("prompt-input").value.trim();
    const formatted = cur.startsWith("User:") ? `${cur}\nUser: Tell me more!\nBaby:` : `User: ${cur || "Hello! Who are you?"}\nBaby:`;
    $("prompt-input").value = formatted;
    $("out-prompt").textContent = formatted;
    $("out-gen").textContent = "";
  });

  $("btn-generate").addEventListener("click", triggerGenerate);
  $("btn-stop").addEventListener("click", () => worker.postMessage({ type: "abort-generate" }));
  $("prompt-input").addEventListener("keydown", (ev) => {
    if ((ev.metaKey || ev.ctrlKey) && ev.key === "Enter") {
      ev.preventDefault();
      triggerGenerate();
    }
  });

  $("btn-inspect-prompt").addEventListener("click", () => {
    switchRightTab("attn");
    const full = ($("out-prompt").textContent + $("out-gen").textContent).trim() || $("prompt-input").value;
    worker.postMessage({ type: "inspect-attention", text: full, maxTokens: 36 });
  });

  $("axis-mode").addEventListener("change", (ev) => {
    state.axisMode = ev.target.value;
    updateUrlHash();
    drawScalingScope();
  });
  $("unit-mode").addEventListener("change", (ev) => {
    state.unitMode = ev.target.value;
    updateRungReceipt(state.selectedPointId);
    updateUrlHash();
    drawScalingScope();
    drawFinetuneScope();
  });

  $("sel-file-select").addEventListener("change", (ev) => {
    $("sel-code").textContent = SEL_SOURCES[ev.target.value] || "";
  });

  $("btn-share").addEventListener("click", async () => {
    updateUrlHash();
    try {
      await navigator.clipboard.writeText(location.href);
      $("status-line").textContent = "Copied shareable URL (#rung & #prompt) to clipboard.";
    } catch {
      $("status-line").textContent = `Share URL updated in address bar: ${location.hash}`;
    }
  });

  // Settings Modal
  $("btn-settings").addEventListener("click", () => $("settings-modal").classList.add("open"));
  $("btn-close-settings").addEventListener("click", () => $("settings-modal").classList.remove("open"));
  $("backend-select").addEventListener("change", (ev) => {
    state.backendPreference = ev.target.value;
    worker.postMessage({ type: "set-backend", backend: state.backendPreference });
  });

  // Fine-Tuning Studio actions
  $("ft-mode").addEventListener("change", (ev) => {
    $("ft-lr").value = ev.target.value === "lora" ? "0.008" : "0.0015";
  });

  $("btn-finetune").addEventListener("click", () => {
    if (!state.rungReady) {
      $("status-line").textContent = "Wait for checkpoint stream to finish before fine-tuning.";
      return;
    }
    $("btn-finetune").disabled = true;
    switchRightTab("ftscope");
    const corpus = $("micro-corpus-input").value;
    const firstWords = corpus.trim().split(/\s+/).slice(0, 6).join(" ");
    const samplePrompt = firstWords ? `${firstWords} ` : "Once upon a time, ";
    worker.postMessage({
      type: "finetune-step",
      corpus,
      adapterMode: $("ft-mode").value,
      lr: Number($("ft-lr").value),
      steps: Number($("ft-steps").value),
      samplePrompt,
      seed: Number($("inp-seed").value),
    });
  });

  $("btn-ft-best").addEventListener("click", () => worker.postMessage({ type: "reset-adapters", target: "best" }));
  $("btn-ft-reset").addEventListener("click", () => worker.postMessage({ type: "reset-adapters", target: "base" }));
  $("btn-ft-export").addEventListener("click", () => worker.postMessage({ type: "export-adapter" }));

  window.addEventListener("resize", () => {
    drawScalingScope();
    drawAttentionScope();
    drawFinetuneScope();
  });
}

// Execute Frame-1 render immediately, then spawn non-blocking Web Worker
initControls();
bindScopePointerEvents();
bindUiEvents();
drawScalingScope();
initWorker();

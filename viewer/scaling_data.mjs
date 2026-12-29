/**
 * Empirical `bigbabytalk` Ladder A Receipts, `.sel` Sources, Blind Prompts & Checkpoint Manifest (`viewer/scaling_data.mjs`).
 *
 * Every loss is reported in exact `Clen`-normalized `nats/char` (`bpc = nats / Math.LN2`) re-evaluated
 * in the `float64` NumPy referee (`bigbabytalk/reference.py`).
 */

export const HF_COMPANION_BASE = "https://huggingface.co/tjamescouch/bigbabytalk-webgpu/resolve/main";
export const HF_KINDERA_84M_REPO = "https://huggingface.co/tjamescouch/kindera-lily-84m";

export const STREAMABLE_CHECKPOINTS = {
  tiny: {
    id: "tiny",
    label: "tiny · 168K BPE (0.33 MB)",
    track: "stories",
    arch: "bpe",
    selProgram: "bpe.sel",
    url: `${HF_COMPANION_BASE}/tiny_bpe_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_v512.json`,
    bytes: 342886,
    weightsSha256: "860ca85763c7993c63a67bfdab08f34e1d9bd1bbf064cf290061543b77324081",
    params: 168576,
    V: 512,
    L: 64,
    DM: 64,
    DK: 16,
    NH: 4,
    DH: 256,
    NL: 2,
    heldoutNats: 1.129,
    ci95: [1.088, 1.170],
    charsPerToken: 2.41,
    cpuFallbackSupported: true,
    gateVerdict: "PASS · Smoke & tokenizer gate: beats 2-gram/4-gram & matches float64 NumPy to < 3e-7",
  },
  A2_1M4: {
    id: "A2_1M4",
    label: "A2_1M4 · 2.93M TinyStories (5.6 MB)",
    track: "stories",
    arch: "bpe",
    selProgram: "bpe.sel",
    url: `${HF_COMPANION_BASE}/a2_1m4_bpe_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_v4096.json`,
    bytes: 5866926,
    weightsSha256: "e5db4854ceaf412c2e5511a30c27158a3bf75a58b3e5bf7d9ed815def32623e7",
    params: 2927424,
    V: 4096,
    L: 128,
    DM: 192,
    DK: 48,
    NH: 4,
    DH: 768,
    NL: 3,
    heldoutNats: 0.4055,
    ci95: [0.399, 0.412],
    charsPerToken: 3.94,
    cpuFallbackSupported: true,
    gateVerdict: "PASS · Ladder A2 anchor 1 (2.20B chars, 1 pass, L=128): 0.406 nats/char (0.403 official valid)",
  },
  A2_5M: {
    id: "A2_5M",
    label: "A2_5M · 6.86M TinyStories (13.1 MB)",
    track: "stories",
    arch: "bpe",
    selProgram: "bpe.sel",
    url: `${HF_COMPANION_BASE}/a2_5m_bpe_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_v4096.json`,
    bytes: 13739654,
    weightsSha256: "0f09c89c5407afdaeacfc5df8f296e036ec5051b3d563bb3a98210c27e3ccd89",
    params: 6856192,
    V: 4096,
    L: 128,
    DM: 256,
    DK: 32,
    NH: 8,
    DH: 1024,
    NL: 6,
    heldoutNats: 0.3599,
    ci95: [0.354, 0.367],
    charsPerToken: 3.94,
    cpuFallbackSupported: true,
    gateVerdict: "PASS · Paired drop -0.0456 [-0.0468, -0.0443] nats/char below A2_1M4 (0.360 nats/char)",
  },
  plays: {
    id: "plays",
    label: "plays · 4.20M CC0 Drama (8.0 MB)",
    track: "dialogue",
    arch: "r2_08",
    selProgram: "grpo.sel",
    url: `${HF_COMPANION_BASE}/plays_r2_08_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_plays_v2048.json`,
    bytes: 8426410,
    weightsSha256: "26d40f0be4f76546b22b91abddf55376489078bb7b2fd64a856f78b9f1749eea",
    params: 4201816,
    V: 2048,
    L: 256,
    DM: 256,
    DK: 64,
    NH: 4,
    DHG: 683,
    NL: 4,
    heldoutNats: 1.165,
    ci95: [1.135, 1.198],
    charsPerToken: 3.05,
    cpuFallbackSupported: true,
    gateVerdict: "PASS · 113 CC0-1.0 Standard Ebooks plays (whole-play split): val min 1.165 nats/char @ 2.71x",
  },
  oasst2: {
    id: "oasst2",
    label: "oasst2 · 4.20M Dialogue Trees (8.0 MB)",
    track: "dialogue",
    arch: "r2_08",
    selProgram: "grpo.sel",
    url: `${HF_COMPANION_BASE}/oasst2_r2_08_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_oasst2_v2048.json`,
    bytes: 8426410,
    weightsSha256: "00cb2424a34fbedd5d79e48a8e1041ba565b36e902763d44a2c630c36207fe68",
    params: 4201816,
    V: 2048,
    L: 256,
    DM: 256,
    DK: 64,
    NH: 4,
    DHG: 683,
    NL: 4,
    heldoutNats: 1.005,
    ci95: [0.980, 1.032],
    charsPerToken: 3.12,
    cpuFallbackSupported: true,
    gateVerdict: "PASS · 4,768 Apache-2.0 OASST2 trees (whole-tree split): val min 1.005 nats/char @ 8.10x",
  },
  A2_20M: {
    id: "A2_20M",
    label: "A2_20M · 23.01M TinyStories (43.9 MB)",
    track: "stories",
    arch: "bpe",
    selProgram: "bpe.sel",
    url: `${HF_COMPANION_BASE}/a2_20m_bpe_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_v4096.json`,
    bytes: 46077206,
    weightsSha256: "99a56848285191ef3b136fcf3a1b12cd84c3e646a92959c3911f06cbee8c6676",
    params: 23012864,
    V: 4096,
    L: 128,
    DM: 448,
    DK: 56,
    NH: 8,
    DH: 1792,
    NL: 8,
    heldoutNats: 0.3232,
    ci95: [0.317, 0.329],
    charsPerToken: 3.94,
    cpuFallbackSupported: false,
    gateVerdict: "PASS · Chinchilla ~110 chars/weight rung: 0.323 nats/char (-0.0367 below A2_5M)",
  },
  A2_80M: {
    id: "A2_80M",
    label: "A2_80M · 84.29M TinyStories (160.9 MB · WebGPU)",
    track: "stories",
    arch: "bpe",
    selProgram: "bpe.sel",
    url: `${HF_COMPANION_BASE}/a2_80m_bpe_fp16.npz`,
    tokenizerUrl: `${HF_COMPANION_BASE}/bpe_v4096.json`,
    bytes: 168683262,
    weightsSha256: "401d645c6bbe2e51a5bca4bab8c1e1cc243f8fbb0cc31d4cc7a7884499e26026",
    params: 84288768,
    V: 4096,
    L: 128,
    DM: 768,
    DK: 64,
    NH: 12,
    DH: 3072,
    NL: 11,
    heldoutNats: 0.2947,
    ci95: [0.289, 0.301],
    charsPerToken: 3.94,
    cpuFallbackSupported: false,
    gateVerdict: "PASS · 84.29M 1-pass anchor: 0.295 nats/char (0.294 valid; 5.55e-17 cuda-f64 parity)",
  },
};

/** Empirical scaling-law & baseline points plotted on the calibrated phosphor scope. */
export const SCALING_POINTS = [
  // Classical n-gram count baselines (horizontal reference lines / points)
  { id: "ngram_1", label: "1-gram mumble", series: "baseline", nTotal: 216, vDm: 0, nats: 3.058, program: "count table", charsRead: "2.19B", note: "Unigram character frequencies on 2.19B TinyStories chars" },
  { id: "ngram_2", label: "2-gram parrot", series: "baseline", nTotal: 46656, vDm: 0, nats: 2.284, program: "count table", charsRead: "2.19B", note: "Smoothed bigram character transition table" },
  { id: "ngram_3", label: "3-gram counts", series: "baseline", nTotal: 140000, vDm: 0, nats: 1.652, program: "count table", charsRead: "2.19B", note: "Full-corpus 3-gram count table (2.19B chars)" },
  { id: "ngram_4", label: "4-gram counts", series: "baseline", nTotal: 500000, vDm: 0, nats: 1.252, program: "count table", charsRead: "2.19B", note: "Full-corpus 2.19B-character 4-gram count table (1.252 nats/c)" },

  // Silicon / babytalk 34K family
  { id: "talk_34k", label: "babytalk talk (34K)", series: "silicon", nTotal: 34112, vDm: 65 * 64, nats: 1.497, program: "taught.sel", charsRead: "0.23M", note: "1-layer L=16 character storyteller (255 KB corpus)" },
  { id: "taught_34k", label: "taught.sel -> talk_lm.v", series: "silicon", nTotal: 34112, vDm: 65 * 64, nats: 1.430, program: "taught.sel", charsRead: "0.23M", note: "Soft-distilled 34,112-weight Q5.11 Verilog chip (97.0% top-1 parity)" },

  // Smoke & tokenizer rungs
  { id: "tiny_char", label: "tiny char.sel", series: "char", nTotal: 111424, vDm: 65 * 64, nats: 1.317, ci: [1.303, 1.331], program: "char.sel", charsRead: "1.31M", streamId: "tiny", note: "3-seed WSD-3 prototyping baseline (1.252 on r2_08)" },
  { id: "tiny", label: "tiny bpe.sel", series: "bpe_early", nTotal: 168576, vDm: 512 * 64, nats: 1.129, ci: [1.088, 1.170], program: "bpe.sel", charsRead: "3.15M", streamId: "tiny", note: "V=512 byte-level BPE smoke rung (streamable 0.33 MB)" },
  { id: "A0_char", label: "A0 char.sel", series: "char", nTotal: 1437504, vDm: 96 * 192, nats: 0.924, ci: [0.916, 0.931], program: "char.sel", charsRead: "17.2M", streamId: "A2_1M4", note: "Reproduces stories.sel @ 17.2M chars; beats 2.19B 4-gram table" },
  { id: "A0_bpe", label: "A0 bpe.sel", series: "bpe_early", nTotal: 2927424, vDm: 4096 * 192, nats: 0.833, ci: [0.825, 0.841], program: "bpe.sel", charsRead: "17.2M", streamId: "A2_1M4", note: "Equal character budget (17.2M chars) with V=4096 BPE" },
  { id: "A1_char", label: "A1 char.sel (L=128)", series: "char", nTotal: 1437504, vDm: 96 * 192, nats: 0.717, ci: [0.710, 0.724], program: "char.sel", charsRead: "110M", streamId: "A2_1M4", note: "A1 context sweep winner L=128 on raw characters (110M chars)" },
  { id: "A1_bpe", label: "A1 bpe.sel (L=128)", series: "bpe_early", nTotal: 2927424, vDm: 4096 * 192, nats: 0.554, ci: [0.547, 0.561], program: "bpe.sel", charsRead: "110M", streamId: "A2_1M4", note: "A1 context sweep winner L=128 (~505 chars) on BPE (110M chars)" },

  // Ladder A2 single-pass 2.20B-character power-law scaling trajectory
  { id: "A2_1M4", label: "A2_1M4 (2.93M)", series: "a2", nTotal: 2927424, vDm: 4096 * 192, nats: 0.4055, ci: [0.399, 0.412], program: "bpe.sel", charsRead: "2.20B (1x)", streamId: "A2_1M4", note: "1 pass over 2.20B TinyStories chars (streamable 5.6 MB)" },
  { id: "A2_5M", label: "A2_5M (6.86M)", series: "a2", nTotal: 6856192, vDm: 4096 * 256, nats: 0.3599, ci: [0.354, 0.367], program: "bpe.sel", charsRead: "2.20B (1x)", streamId: "A2_5M", note: "1 pass over 2.20B TinyStories chars (streamable 13.1 MB)" },
  { id: "A2_20M", label: "A2_20M (23.01M)", series: "a2", nTotal: 23012864, vDm: 4096 * 448, nats: 0.3232, ci: [0.317, 0.329], program: "bpe.sel", charsRead: "2.20B (1x)", streamId: "A2_20M", note: "Chinchilla ~110 chars/weight sweet spot (streamable 43.9 MB)" },
  { id: "A3_40M", label: "A3_40M (44.63M · 4x)", series: "a3", nTotal: 44634240, vDm: 4096 * 576, nats: 0.3053, ci: [0.299, 0.312], program: "bpe.sel", charsRead: "8.80B (4x)", streamId: "A2_20M", note: "4-pass judge_a2 knee N*=40M (8.80B chars, 0 memorization)" },
  { id: "A2_80M", label: "A2_80M (84.29M)", series: "a2", nTotal: 84288768, vDm: 4096 * 768, nats: 0.2947, ci: [0.289, 0.301], program: "bpe.sel", charsRead: "2.20B (1x)", streamId: "A2_80M", note: "1 pass over 2.20B TinyStories chars; 5.55e-17 CUDA f64 parity (streamable 160.9 MB)" },

  // Separate human-authored dialogue tracks
  { id: "plays", label: "plays (113 CC0 Drama)", series: "dialogue", nTotal: 4201816, vDm: 2048 * 256, nats: 1.165, ci: [1.135, 1.198], program: "grpo.sel", charsRead: "43.0M (2.7x)", streamId: "plays", note: "113 CC0-1.0 Standard Ebooks plays on r2_08 (streamable 8.0 MB)" },
  { id: "oasst2", label: "oasst2 (4,768 Trees)", series: "dialogue", nTotal: 4201816, vDm: 2048 * 256, nats: 1.005, ci: [0.980, 1.032], program: "grpo.sel", charsRead: "124.5M (8.1x)", streamId: "oasst2", note: "Apache-2.0 OpenAssistant trees on r2_08 (streamable 8.0 MB)" },
  { id: "simplewiki_70m", label: "simplewiki+chat (70.0M)", series: "dialogue", nTotal: 70036224, vDm: 4096 * 768, nats: 0.989, ci: [0.982, 1.041], program: "dream.sel", charsRead: "87.4M (0.20x)", streamId: "oasst2", note: "0.20-pass 70.04M r2_08 throughput & Dream Step-0 gate (+0.026)" },
];

/** Pre-fitted power-law parameters `L(N) = E_inf + A * N^(-alpha)` across parameter-axis conventions (`results/ladder/README.md` §3). */
export const SCALING_FITS = {
  total: { label: "Total N", eInf: 0.2592006, coeffA: 68.93825, alpha: 0.413664, rmse: 0.00139 },
  tied: { label: "Tied (N - V·DM)", eInf: 0.2468, coeffA: 19.482, alpha: 0.3315, rmse: 0.00102 },
  core: { label: "Non-Embed (N - 2V·DM)", eInf: 0.2153, coeffA: 4.198, alpha: 0.2124, rmse: 0.00041 },
};

export function paramCountForAxis(pt, axisMode = "total") {
  if (axisMode === "tied") return Math.max(200, pt.nTotal - pt.vDm);
  if (axisMode === "core") return Math.max(200, pt.nTotal - 2 * pt.vDm);
  return pt.nTotal;
}

/** Exact 1-page `.sel` programs from `src/models/` and `viewer/sel/` for transparent inspection. */
export const SEL_SOURCES = {
  "bpe.sel": `-- src/models/bpe.sel: Byte-Pair Encoded Big Baby (subword Ladder A variant)
Dtr = windows(Str, L)
Dte = data(Xte, Yte)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \\x. Em[x]
posenc(n, d) ? P[n, d]  = \\xs. xs + P

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 1000) batch 64 warmup 100 decay cosine measure 1024

full_chars = E[(x, y) ~ Dte] +[i] Clen[y[i]]
tail_chars = E[(x, y) ~ Dte] +[i: L2..L-1] Clen[y[i]]
loss       = (E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i])) / full_chars
tail_loss  = (E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i])) / tail_chars`,

  "char.sel": `-- src/models/char.sel: Character-level Big Baby (raw uint8 Ladder A baseline)
Dtr = windows(Str, L)
Dte = data(Xte, Yte)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \\x. Em[x]
posenc(n, d) ? P[n, d]  = \\xs. xs + P

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (M[i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 norm(x) + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))

block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> posenc(L, DM) >> (block(DM, DK, NH, DH) ** NL) >> out(DM, V)

fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
loss = E[(x, y) ~ Dte] +[i] xent(net(x)[i], y[i]) / L
tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)`,

  "taught.sel": `-- src/models/taught.sel: 34,112-weight Silicon Baby (matches babytalk talk_lm.v)
L = 16
Dtr = data(Xtr, Ytr, Ptr)
Dte = data(Xte, Yte)

pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)

embed(v, d)  ? Em[v, d] = \\x. Em[x]
posenc(n, d) ? P[n, d]  = \\xs. xs + P
attn(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \\xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] (M[i, j] - (Wq xs[i]) . (Wk xs[j]))] (Wv xs[j])
ffn(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] = map(\\x. x + W2 relu(W1 x + b1) + b2)
out(dm, v)  ? Wo[v, dm] = map(\\x. Wo norm(x))

net = embed(V, 64) >> posenc(L, 64) >> attn(64, 32) >> ffn(64, 128) >> out(64, V)
soft_xent(logits, p) = lse[c] logits[c] - p . logits
taught = @ E[(x, y, p) ~ Dtr] +[i] (0.5 xent(net(x)[i], y[i]) + 0.5 soft_xent(net(x)[i], p[i])) / L`,

  "grpo.sel": `-- src/models/grpo.sel: Continual Dialogue & GRPO on r2_08 (ALiBi + RMSNorm + SwiGLU)
pos = linspace(0, L - 1, L)
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j] = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])

rms(x)  = x / sqrt(mean(x * x) + 1e-5)
silu(u) = u * sigmoid(u)
embed(v, d) ? Em[v, d] = \\x. Em[x]

attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \\xs. y
  where q[h, i] = Wq[h] rms(xs[i]),
        k[h, j] = Wk[h] rms(xs[j]),
        v[h, j] = Wv[h] rms(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] (alibi[h, i, j] - q[h, i] . k[h, j])] v[h, j]

ffn(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
  map(\\x. (\\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
out(dm, v) ? Wo[v, dm] = map(\\x. Wo rms(x))
block(dm, dk, nh, dh) = attn(dm, dk, nh) >> ffn(dm, dh)
net = embed(V, DM) >> (block(DM, DK, NH, DHG) ** NL) >> out(DM, V)`,

  "dream.sel": `-- src/models/dream.sel: Dream-phase Wake-Sleep Context Distillation on r2_08
soft_xent(logits, p) = lse[c] logits[c] - p . logits
kl_tok(nll, rnll) = exp(clip(nll - rnll, 0 - 10, 10)) - (nll - rnll) - 1

fit = @ E[(x, y, p, rnll, m_d, m_sft) ~ Dtr]
  +[i] (m_d[i] * (soft_xent(logits[i], p[i]) + BETA * kl_tok(nll[i], rnll[i])) + ALPHA_SFT * m_sft[i] * nll[i]) / L
  where logits = net(x),
        nll[i] = xent(logits[i], y[i])`,

  "diloco.sel": `-- src/models/diloco.sel: Outer DiLoCo Nesterov Momentum Step (Metal + CUDA + CPU)
vel_next[i]   = MU * Vel[i] + Delta[i]
lookahead[i]  = MU * vel_next[i] + Delta[i]
theta_next[i] = Theta[i] - ETA * lookahead[i]
nesterov_rule(x, g, v) = (x - ETA * (MU * (MU * v + g) + g), MU * v + g)`,

  "finetune_vjp.sel": `-- viewer/sel/finetune_vjp.sel: Browser WebGPU LoRA & Last-Block Symbolic VJP ('[Theta])
ua_out(th)[r: 0..R-1, d: 0..DM-1] = th[r * DM + d]
ub_out(th)[v: 0..V-1, r: 0..R-1]  = th[R * DM + v * R + r]
ua_ffn(th)[r: 0..R-1, d: 0..DM-1] = th[R * DM + V * R + r * DM + d]
ub_ffn(th)[d: 0..DM-1, r: 0..R-1] = th[2 * R * DM + V * R + d * R + r]

lora_bpe_fn(th) =
  (+[i] xent(logits[i], Y_seq[i])) / (+[i] Clen[Y_seq[i]])
  where a_o = ua_out(th), b_o = ub_out(th), a_f = ua_ffn(th), b_f = ub_ffn(th),
        h_top = map(\\x. x + W2_top relu(W1_top norm(x) + b1_top) + b2_top + b_f (a_f norm(x))) (H_mid),
        logits = map(\\h. Wo_out norm(h) + b_o (a_o norm(h))) (h_top)

lora_val  = lora_bpe_fn(Theta_lora)
lora_grad = '[Theta_lora] lora_bpe_fn(Theta_lora)`,
};

/** All 50 frozen blind evaluation prompts from `prompts/blind_50.txt`. */
export const BLIND_50_PROMPTS = [
  "Once upon a time, there was a little owl who was afraid of the dark. One night,",
  "Lily opened the small wooden box under her bed and gasped. Inside it was",
  "\"Please don't touch the red button,\" said Dad, putting down his wrench. Tom looked at",
  "One rainy afternoon, Ben and his dog Max found a muddy key by the garden gate.",
  "There was once a tiny tugboat named Pip who wanted to cross the wide ocean.",
  "Mia loved to bake bread with her grandma, except when the dough began to",
  "In the middle of the quiet library, a green frog jumped right onto the librarian's",
  "Sam had two shiny coins in his pocket: one for an apple, and one for",
  "\"If we share the umbrella, neither of us will get soaked,\" said Anna, but Leo",
  "Once upon a time, a friendly snowman wished he could see what summer looked like.",
  "Every morning at sunrise, the old clockmaker wound every clock except the silver one.",
  "Lucy tried to tie her yellow shoelaces three times, and on the third try",
  "Down at the bottom of the fishbowl, Barnaby the snail was planning a very slow",
  "\"Where did all the strawberries go?\" asked Mom, looking at Timmy's bright red",
  "A brave little ant named Kip carried a crumb twice his size up the steep",
  "When the lights went out during supper, Grandpa lit a tall white candle and said,",
  "On the highest branch of the apple tree sat a kite that nobody could reach.",
  "\"That isn't a rock,\" whispered Sara as the gray shell slowly began to move.",
  "Once upon a time, there was a paintbrush that only liked to paint blue skies.",
  "Benny the rabbit promised to watch his sister's carrot while she went for water.",
  "The toy train chugged around the track four times before the bridge suddenly",
  "\"I can't sleep because the moon is too bright,\" complained the little bear.",
  "At the village market, Nora traded her cracked teapot for three speckled",
  "Max built the tallest block tower in the classroom, right up until the classroom cat",
  "Once upon a time, in a cozy burrow under an oak root, two badgers argued over",
  "\"Hold the flashlight steady,\" whispered Dad as they peeked behind the washing machine.",
  "Clara wanted to whistle like the robins in the hedge, so she pursed her lips and",
  "The little blue tractor worked hard all autumn, pulling heavy carts of orange",
  "\"Wait for me!\" called Pip, flapping his short wings after the older geese.",
  "Inside her yellow raincoat pocket, Rosie discovered a crumpled map of the backyard.",
  "Once upon a time, a clumsy dragon sneezed and accidentally toasted his own",
  "Whenever the wind blew from the north, the weathervane rooster spun three times and",
  "Tommy wanted to wrap Mom's birthday gift by himself, even though the tape kept",
  "By the edge of the pond, a paper boat floated past three sleepy turtles.",
  "\"Why is your backpack wiggling?\" asked the teacher when Leo walked into class.",
  "Once upon a time, there was a bell on a bicycle that had lost its ring.",
  "Eva planted five sunflower seeds in a row and watered them every Tuesday.",
  "The kitten climbed effortlessly up the curtains, then realized she had no idea how to",
  "\"We can build a bridge out of flat stones,\" suggested Maya, rolling up her sleeves.",
  "A squirrel named Nutmeg hid forty acorns for winter and immediately forgot where",
  "When the ice cream truck turned onto Oak Street, Sam only had one mitten on.",
  "Once upon a time, a shy scarecrow wished the crows would stay and talk to him.",
  "Oliver mixed blue paint and yellow paint on his paper plate, expecting purple, when",
  "\"Be very quiet,\" whispered Mom, pointing toward the tall grass beside the barn.",
  "The wooden rocking horse in the attic hadn't rocked in ten years until",
  "Ruby found a lost mitten on the snowy swing and decided to look for its owner.",
  "\"I don't like soup without crackers,\" said Jack, folding his arms at the table.",
  "Once upon a time, two twin fireflies practiced blinking in code across the meadow.",
  "As the ferry pulled away from the dock, Emma waved her red scarf until",
  "The moral of the story wasn't what anyone expected when the fox returned the",
];

export const DEFAULT_MICRO_CORPUS = `Captain Brass adjusted his brass spyglass atop the lighthouse balcony. Every evening when the emerald fog rolled across Whispering Harbor, the clockwork gulls clicked their copper wings three times and chimed the harbor bell.

"Steady the lantern, Barnaby!" called Captain Brass, tapping his compass against the iron railing. "When the tide turns silver, the starlight packet boat sails past Lantern Reef with crates of cinnamon marmalade."

Barnaby polished the crystal lens until it gleamed like a small captive sun. Down below on the cobblestones, the harbor baker set out warm braided loaves beside a kettle of spiced cider, waiting for the clockwork gulls to signal landfall.

Whenever a visitor climbed the spiral lighthouse stairs, Captain Brass offered a mug of spiced cider and pointed toward Lantern Reef. "Listen for three copper clicks," he chuckled, "and watch the silver tide carry the packet boat home."`;

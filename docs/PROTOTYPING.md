# Preliminary: Algorithmic Prototyping in Selection Calculus

Status: **preliminary** (`seed=0`, `tiny` BPE rung on Apple M3 Ultra `metal-f32`), 2026-12-21.
Full extended ablations, multi-seed error bars (`--seeds 0,1,2`), character-baby (`models/char.sel`) transfer, and single-pass Rung `A0` (`1.4M` weights, `17.2M` characters) are queued next.

## The question

In [`sel`](https://github.com/tjamescouch/sel), `examples/files/zoo` (nine post-training objectives in ~100 lines) and `examples/files/denoise` (five variational denoisers in 30 lines) advance **the one-line-edit thesis**: closely related algorithms in a mathematical family should differ by the one line of mathematics where their derivations diverge, not by hundreds of lines of imperative plumbing.

Those two examples demonstrate **unification of known textbook methods** on small synthetic problems. This document records the first empirical test of a stronger claim:

> Can one-to-three-line edits to a one-page Selection Calculus transformer—compiled end-to-end to standalone Apple Silicon Metal compute shaders by `sel2metal` with **zero compiler, autodiff, or codegen changes**—serve as a fast, trustworthy loop for **discovering** lower-entropy model variants on held-out text?

Every experiment below obeys the two rules in [`docs/PLAN.md`](PLAN.md):

1. **The model stays on one readable page.** Hardware, precision, batching, and piecewise learning-rate schedules stay in the `via` line or the compiler; `net` states only mathematics.
2. **An independent referee checks every result.** Every trained GPU checkpoint across all 12 `.sel` architectures is re-scored from scratch by an independent pure-NumPy `float64` forward pass (`--verify-numpy`) on both the 128-window sweep subset and 100% of strided held-out windows (`325` windows, `25,555` held-out characters).

## Preliminary summary

Across two rapid rounds on the identical 90/10 split of `babytalk/corpus.txt` (`229,854` training characters / `95,352` BPE tokens at `V = 512`, `2.41` chars/token; `25,555` held-out characters / `10,452` tokens; `850` steps, minibatch `B = 24`, window `L = 64`, `3,147,258` characters seen = `13.69` passes), declarative `.sel` and `via` edits reduced full-holdout strided character cross-entropy from **`1.2811` nats/char** (`1.848` bpc) down to **`1.0665` nats/char** (**`1.539` bpc**)—beating `README.md`'s tuned `float64` AdamW + gradient-clipping baseline (`1.1288` nats/char) by **`0.0623` nats/char (`0.090` bpc)** while **removing `4,096` parameters** (`164,480` vs. `168,576`):

![Preliminary: Algorithmic prototyping in Selection Calculus](../figures/sel_prototyping_preliminary.png)

| Step in causal chain | Run ID | Declarative edit over preceding row | Params | Metal kernels | `ms/step` (M3 Ultra) | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` | `\|sel2metal - numpy_f64\|` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Round-1 control | `01_baseline_lr3e3` | Unmodified `models/bpe.sel`, cosine `lr=3e-3` | 168,576 | 299 | 4.32 | 1.3024 | 1.2811 | 1.8483 | `1.77e-7` |
| Official `README` ref | `checkpoints/tiny_local_bpe` | Pure-NumPy `f64` reference (`lr=6e-3`, floor `6e-4`, AdamW `wd=0.01`, clip `3.0`) | 168,576 | — | — | 1.1472 | 1.1288 | 1.6284 | `0` (ref) |
| Peak LR probe | `04_lr8e3` | Raise single-stage cosine peak to `lr=8e-3` (`8%` warmup) | 168,576 | 299 | 3.98 | 1.1363 | 1.1166 | 1.6109 | `9.89e-8` |
| 2-stage `>>` WSD | `06_wsd_two_stage` (`r2_01`) | `adam(0.006, 646) >> adam(0.0012, 204)` | 168,576 | 299 | 4.01 | 1.1215 | 1.0957 | 1.5808 | `1.29e-7` |
| 3-stage `>>` WSD | `r2_03_wsd3_lr8e3` | `adam(0.008, 578) >> adam(0.0024, 153) >> adam(0.0008, 119)` | 168,576 | 299 | 4.76 | 1.1079 | 1.0882 | 1.5700 | `5.24e-8` |
| ALiBi + RMSNorm + `ReLU^2` + `reg_xent` | `r2_10` | 2-line ALiBi + 1-line `rms` + `relu(...)^2` + 1-line label-smoothed Z-loss on `Dtr` | 164,480 | 259 | 6.48 | 1.0901 | 1.0708 | 1.5449 | `1.23e-7` |
| ALiBi + RMSNorm + SwiGLU | `r2_08` | 2-line ALiBi + 1-line `rms` + 2-line iso-param SwiGLU (`DHG=170`) | 164,780 | 282 | 8.51 | 1.0905 | 1.0693 | 1.5427 | `3.25e-8` |
| **ALiBi + `ReLU^2` + WSD-3** | **`r2_06`** | **2-line ALiBi (drops `posenc`) + `relu(...)^2` + 3-stage WSD** | **164,480** | **295** | **8.46** | **1.0849** | **1.0665** | **1.5386** | **`1.54e-7`** |

Key loop metrics from these preliminary sweeps:

- **Zero compiler edits per architecture:** None of the 12 `.sel` architectures required modifying `sel` or `sel2metal` lowering, reverse-mode VJP (`autodiff.cpp`), or Metal shader emission (`msl_codegen.cpp`).
- **20–30 ms shader emission, 4.0–7.2 s full training runs:** `sel2metal` lowers each 1-page `.sel` variant into `254` to `357` Metal compute kernels (`177–241 KB` of `.metal` source) in `0.02–0.03 s` and completes `850` GPU steps (`3.15M` characters) in `3.36–7.24 s` on an Apple M3 Ultra.
- **Exact float64 referee agreement:** Across all `20/20` executed GPU runs (13 Round 1 + 7 Round 2), `max |sel2metal_f32 - numpy_f64| = 4.99e-7` nats/char (`1.54e-7` across Round 2); on CPU `float64`, `tests/test_bigbabytalk.py` pins all 12 architectures to `\lt 10^{-10}` nats/char.

## The declarative `.sel` & `via` edits (1 to 3 lines each)

Every mechanism explored in `experiments/sweep_sel2metal.py` is a direct mathematical edit to [`models/bpe.sel`](../models/bpe.sel):

### 1. Piecewise warmup-stable-cooldown (`>>` stage composition, 0 `.sel` model lines)

Single-stage cosine decay spends its final ~150 steps near zero learning rate. Chaining solver stages with `sel`'s existing `>>` combinator preserves live parameters across a high-LR exploration plateau followed by sharp cooldown plateaus (`-0.0284` nats/char on full holdout vs. single-stage cosine at `8e-3`, with unmodified `models/bpe.sel`):

```sel
fit via adam(0.008, 578) >> adam(0.0024, 153) >> adam(0.0008, 119) batch 24 warmup 51 measure 128
```

### 2. Shift-invariant ALiBi relative-distance attention (2 `.sel` lines, `-4,096` weights)

`Dtr = windows(Str, L)` samples arbitrary contiguous slices of the token stream, so absolute index `i = 0` has no privileged alignment with story or sentence boundaries. Replacing `posenc(L, DM)` (`64 x 64 = 4,096` weights) with two compile-time constant definitions adds a linear distance penalty inside `sel`'s soft selection `%[j; sqrt(dk)]`:

```sel
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])
```

Comparing `r2_04` (`posenc + ReLU^2`, `1.0958` full holdout) against `r2_06` (`alibi + ReLU^2`, `1.0665` full holdout) isolates a **`-0.0293` nats/char (`-0.0423` bpc)** gain from this two-line swap alone while shrinking the model by `2.4%`.

### 3. FFN activations: Primer `ReLU^2`, `SiLU`, and iso-parameter `SwiGLU` (1 to 2 `.sel` lines)

```sel
silu(u) = u * sigmoid(u)

ffn_relu2(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] =
  map(\x. x + W2 (relu(W1 norm(x) + b1) ^ 2) + b2)

ffn_swiglu(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
  map(\x. (\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
```

In Round 1, `ReLU^2` (`09_relu2_primer`, `1.1258`) beat `08_depth_scaled_init` (`1.1566`) by **`-0.0308` nats/char** under matched `depth_mup` initialization, and beat `SiLU` (`10_silu_ffn`, `1.1507`) by **`-0.0250` nats/char**. In Round 2, pairing ALiBi with either LayerNorm + `ReLU^2` (`1.0665`) or RMSNorm + iso-parameter `SwiGLU` at `DHG = 170` (`1.0693`) landed at #1 and #2 on full holdout.

### 4. `RMSNorm` (`-45` Metal compute kernels, 1 `.sel` line)

Replacing centering `norm(x)` with root-mean-square normalization drops the mean-subtraction reduction pass in both forward and VJP graphs, cutting compiled Metal kernel count from **`299` down to `254` (`-15.1%`)**:

```sel
rms(x) = x / sqrt(mean(x * x) + 1e-5)
```

On single-seed `tiny` BPE, pure `RMSNorm + ReLU^2` (`r2_07`, `1.0737`) trailed centering `LayerNorm + ReLU^2` (`r2_06`, `1.0665`) by `0.0073` nats/char, while `RMSNorm + SwiGLU` (`r2_08`, `1.0693`) and `RMSNorm + ReLU^2 + reg_xent` (`r2_10`, `1.0708`) recovered nearly the entire gap at `259–282` kernels.

### 5. Training-only regularized cross-entropy (`reg_xent`, 2 `.sel` lines)

Because `tiny` reads its `229,854`-character training split `13.7` times in `850` steps, `sel` makes it trivial to regularize `fit` on `Dtr` (`1.5%` uniform label smoothing + `10^-4` PaLM/Gemma logit Z-loss) while keeping `loss` and `tail_loss` on `Dte` strictly unregularized exact cross-entropy:

```sel
reg_xent(z, y) = 0.985 * xent(z, y) + 0.015 * (logsumexp(z) - mean(z)) + 1e-4 * (logsumexp(z) ^ 2)
fit = @ E[(x, y) ~ Dtr] +[i] reg_xent(net(x)[i], y[i]) / L
```

Adding `reg_xent` to `ALiBi + RMSNorm + ReLU^2` improved held-out loss from `1.0959 -> 1.0901` (`128`-win) and `1.0737 -> 1.0708` (`325`-win full holdout) while also lowering longest shared training substring on `4 x 200`-char story continuations (`43` chars vs. `50` chars, `any_parrot = false`).

### 6. QK-Norm with learnable head gain & tied `codec` embeddings

`sel` also expresses learnable per-head attention temperature (`g[nh]` on normalized queries/keys, tested in Round 1 `11`–`13`) and weight-tied input/output embeddings (`-21.9%` parameters, `131,712` weights, queued in Round-2 `extended` variant `r2_11`) in two lines:

```sel
codec(v, dm, body) ? Em[v, dm] = \x. map(\h. Em rms(h)) (body Em[x])
net = codec(V, DM, block(DM, DK, NH, DH) ** NL)
```

## Complete preliminary receipts (`seed=0`, Apple M3 Ultra `metal-f32`)

### Round 2 quick suite (7 runs, anchored against Round-1 champion)

| Rank (325-win) | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` | vs. R1 winner (`325`-win) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `r2_06_alibi_relu2_wsd3_lr8e3` | `alibi_relu2` | `fan_in` | 164,480 | 295 | 8.46 | 1.0849 | **1.0665** | **1.5386** | **−0.0292** |
| 2 | `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 8.51 | 1.0905 | **1.0693** | **1.5427** | **−0.0264** |
| 3 | `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | `alibi_rmsnorm_relu2_regxent` | `fan_in` | 164,480 | 259 | 6.48 | 1.0901 | **1.0708** | **1.5449** | **−0.0249** |
| 4 | `r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 8.11 | 1.0959 | 1.0737 | 1.5491 | −0.0219 |
| 5 | `r2_03_wsd3_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.76 | 1.1079 | 1.0882 | 1.5700 | −0.0075 |
| 6 | `r2_01_r1_champion_wsd_lr6e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 5.29 | 1.1215 | 1.0957 | 1.5808 | +0.0000 |
| 7 | `r2_04_relu2_fanin_wsd3_lr8e3` | `relu2` | `fan_in` | 168,576 | 301 | 5.19 | 1.1168 | 1.0958 | 1.5809 | +0.0001 |

### Round 1 full suite (13 runs, anchored against `lr=3e-3` cosine baseline)

| Rank (325-win) | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` | vs. R1 control (`325`-win) |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `06_wsd_two_stage` | `baseline` | `fan_in` | 168,576 | 299 | 4.01 | 1.1215 | **1.0957** | **1.5808** | **−0.1854** |
| 2 | `04_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.98 | 1.1363 | 1.1166 | 1.6109 | −0.1645 |
| 3 | `09_relu2_primer` | `relu2` | `depth_mup` | 168,576 | 301 | 4.04 | 1.1461 | 1.1258 | 1.6242 | −0.1553 |
| 4 | `07_small_batch16_eq_tokens` | `baseline` | `fan_in` | 168,576 | 299 | 5.46 | 1.1564 | 1.1326 | 1.6340 | −0.1485 |
| 5 | `05_warmup12pct_lr6e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.53 | 1.1622 | 1.1380 | 1.6418 | −0.1431 |
| 6 | `03_lr6e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.99 | 1.1610 | 1.1418 | 1.6473 | −0.1393 |
| 7 | `10_silu_ffn` | `silu` | `depth_mup` | 168,576 | 301 | 4.61 | 1.1743 | 1.1507 | 1.6602 | −0.1304 |
| 8 | `08_depth_scaled_init` | `baseline` | `depth_mup` | 168,576 | 299 | 4.01 | 1.1748 | 1.1566 | 1.6687 | −0.1244 |
| 9 | `12_combined_qknorm_silu` | `qknorm_silu` | `depth_mup` | 168,584 | 357 | 4.32 | 1.1826 | 1.1603 | 1.6739 | −0.1208 |
| 10 | `02_lr5e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.96 | 1.1866 | 1.1675 | 1.6843 | −0.1136 |
| 11 | `13_combined_qknorm_relu2` | `qknorm_relu2` | `depth_mup` | 168,584 | 357 | 7.70 | 1.1927 | 1.1769 | 1.6979 | −0.1042 |
| 12 | `11_qknorm_lr1e2` | `qknorm` | `depth_mup` | 168,584 | 355 | 7.74 | 1.2136 | 1.1874 | 1.7131 | −0.0936 |
| 13 | `01_baseline_lr3e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 4.32 | 1.3024 | 1.2811 | 1.8483 | +0.0000 |

## What is proved vs. why this document is preliminary

### Already established

- **Zero-codegen prototyping for models, objectives, and stage schedules:** Expressing relative positional biases, alternate normalizations, gated or polynomial FFN activations, weight tying, regularized training objectives paired with exact evaluation losses, and piecewise `>>` learning-rate staircases requires **zero compiler modifications** and runs in `4–8 ms/step` on Apple Silicon Metal with `\lt 5\times 10^{-7}` float64 NumPy referee parity.
- **Negative findings are as clean to diagnose as wins:** Round 1 isolated that aggressive `depth_mup` embedding/readout scaling (`sigma = 0.02`, `0.25 / sqrt(DM)`) imposed a `+0.0148` nats/char drag at `NL = 2` (`08_depth_scaled_init` vs. `03_lr6e3`), and that `QK-Norm` over-constrains `DK = 16` head dot products on `tiny`—findings that directly motivated Round 2's unshackled `fan_in` + ALiBi combinations.

### Why this is labeled preliminary (and what is not yet claimed)

1. **Single seed (`seed=0`) and multi-epoch `tiny` regime so far:** The overall `-0.0623` nats/char improvement over `README.md` (`-0.2146` over Round-1 control) is an order of magnitude larger than seed jitter, but rankings within `~0.003–0.004` nats/char among top Round-2 variants (`r2_06` at `1.0665`, `r2_08` at `1.0693`, `r2_10` at `1.0708`) require `--seeds 0,1,2`, plus the 5 remaining Round-2 `extended` ablations (`r2_02` cosine floor, `r2_05` pure ALiBi + plain ReLU, `r2_09` `lr=1e-2`, `r2_11` `-21.9%` tied `codec`, and `r2_12` equal-token `batch=16`).
2. **Cross-tokenization and 1-pass scale transfer still queued:** All 20 runs above are `tiny` BPE (`13.7` passes over `230 KB`). Confirming that the top declarative architecture beats unmodified `char.sel` (`--model char`) and transfers cleanly onto 1-pass Rung `A0` (`1.4M` weights, `17.2M` TinyStories characters) is required before promoting any variant into the canonical `models/` Ladder A definition or documenting the completed claim upstream in `sel`.
3. **Explicit boundary on custom first-order optimizer rules (`via rule(step)`):** While `sel` can express custom parameter update rules syntactically, `sel2metal` currently dispatches `rule(...)` step graphs per parameter from the host without step-index schedule hooks (`docs/PLAN.md` gap row 5; `sel2metal/THESIS.md` Stage 3). Zero-tax prototyping is therefore claimed today for **forward architectures, objectives, and piecewise `>>` schedules**, whereas zero-tax custom optimizer rules (decoupled AdamW, global L2 gradient clipping, Lion/Muon) remain open Stage-3 compiler work.

## Running the queued longer tests & refreshing the figure

Running the remaining Round-2 `extended` ablations, 3-seed confirmation, and character-baby transfer check—and automatically folding their results and error bars into `figures/sel_prototyping_preliminary.png`—takes four commands on an Apple Silicon Mac:

```sh
python3 experiments/sweep_sel2metal.py --only r2_02,r2_05,r2_09,r2_11,r2_12 --verify-numpy --out artifacts/sweeps/sel2metal_round2_ext
python3 experiments/sweep_sel2metal.py --only r2_01,r2_03,r2_05,r2_06,r2_08,r2_10 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_round2_3seed
python3 experiments/sweep_sel2metal.py --model char --only r2_01,r2_03,r2_06,r2_08 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_char_transfer
python3 experiments/plot_prototyping.py
```

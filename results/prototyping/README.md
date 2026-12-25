# Preliminary: Algorithmic Prototyping in Selection Calculus

Status: **preliminary** (`tiny` rung across **55 Apple M3 Ultra `metal-f32` runs**: 25 Round-1 & Round-2 configurations, `n = 3` seeds `0..2` on key variants, and `n = 3` cross-tokenizer transfer onto `src/models/char.sel`), 2026-12-21.
Labeled preliminary pending single-pass scale-up on **Rung `A0` (`1.4M` weights, `17.2M` TinyStories characters)** with disjoint `val` / `test` splits and per-variant peak-LR sweeps before changing any canonical `models/` Ladder A program.

## Scope: what is being tested (and what is not)

In [`sel`](https://github.com/tjamescouch/sel), `examples/files/zoo` (nine post-training objectives in ~100 lines) and `examples/files/denoise` (five variational denoisers in 30 lines) test **the one-line-edit thesis**: closely related algorithms in a mathematical family should differ by the lines of mathematics where their derivations diverge, rather than framework plumbing.

Every architectural and schedule mechanism evaluated here—piecewise warmup-stable-decay (`WSD`), ALiBi relative-distance attention, Primer squared-ReLU (`ReLU^2`), `RMSNorm`, `SwiGLU`, `QK-Norm`, tied input/output embeddings (`codec`), and label-smoothed + logit-Z-loss cross-entropy (`reg_xent`)—is already published in the literature. Nothing here proposes a new ML mechanism. Instead, this study tests a compiler and prototyping-loop question (`experiments.sweep_sel2metal.render_sel_variant`, `char_loss_variant_numpy`):

> Can published transformer variations and their combinations be expressed as 1-to-3-line mathematical edits on a one-page `.sel` program and lowered end-to-end to deterministic Apple Silicon Metal compute shaders by `sel2metal`—with zero compiler, autodiff, or Metal codegen edits, ~4-second iteration times, and `float64` referee checks—to run rapid ablations on real text?

```math
\mathrm{alibi}_{h,i,j} \;=\; M_{i,j} + \sqrt{d_k}\,2^{-8(h+1)/N_H}\max(i - j,\, 0),
\qquad
\mathrm{SwiGLU}(x) \;=\; x + W_2\big(\mathrm{silu}(W_g\,\mathrm{rms}(x) + b_g) \odot (W_u\,\mathrm{rms}(x) + b_u)\big) + b_2
```

## Summary of findings: tooling vs. empirical ML signal

Separating **tooling checks**, **schedule tuning**, and **matched-schedule architectural deltas** across the 55 runs (`229,854` training characters, `25,555` held-out characters, `850` base steps, `B = 24`, `L = 64` on Apple M3 Ultra `metal-f32`) gives three results:

<img src="prototyping.png" width="880" alt="Preliminary: Prototyping published transformer variants in Selection Calculus">

1. **Compiler and `float64` referee parity across all 55 runs.**
   - **Zero compiler edits:** All 12 `.sel` architectures compiled through `sel2metal`'s Ranked Tensor SSA, reverse-mode VJP (`autodiff.cpp`), and Metal shader emitter (`msl_codegen.cpp`) with 0 C++ lines modified (`254–357` Metal kernels emitted in `20–30 ms`).
   - **Deterministic GPU execution:** Warm 850-step Metal `f32` runs took `3.24–4.08 s` (`3.8–4.8 ms/step`). Re-running `seed = 0` across independent sweep invocations reproduced terminal losses to all 16 IEEE-754 digits.
   - **55/55 independent `float64` referee checks passing:** Every solved GPU checkpoint matched `experiments.sweep_sel2metal.char_loss_variant_numpy` within `5.71e-7 nats/char` (`< 1e-10` on CPU `float64` across all 12 architectures in `tests/test_bigbabytalk.py`).
2. **On raw characters ([`src/models/char.sel`](../../src/models/char.sel), `V = 65`, `5.68` passes, `3 seeds`), matched-schedule `.sel` edits lower held-out loss by `0.050` to `0.065` nats/char.**
   - Under the 3-stage WSD schedule (`r2_03`, `1.317 ± 0.014` across `seeds = 0, 1, 2` on all `797` strided holdout windows), `ALiBi + ReLU^2` (`r2_06`, `107,264` params, `-4,096` weights) scores `1.267 ± 0.002` (per-seed `1.265..1.268`, `-0.050` mean delta), and `ALiBi + RMSNorm + SwiGLU` (`r2_08`, `107,564` params, `-3,796` weights) scores `1.252 ± 0.005` (per-seed `1.247..1.257`, `-0.065` mean delta vs. WSD-3). All three seeds of both variants score lower than all three seeds of both unmodified controls by `0.036` to `0.076` nats/char.
3. **On subword BPE ([`src/models/bpe.sel`](../../src/models/bpe.sel), `V = 512`, `13.69` passes), schedule tuning accounts for most of the gain over Round-1's `lr = 3e-3` baseline, and the top architectural variants tie within `n = 3` seed spread.**
   - Raising LR and switching unmodified `bpe.sel` from single-stage cosine `3e-3` (`01_baseline_lr3e3`, `1.281`, single run) to WSD (`r2_01` `1.089 ± 0.013`; `r2_03` `1.088 ± 0.012`, `3 seeds`) accounts for `-0.193 nats/char`.
   - Relative to matched-schedule WSD-3 (`1.088 ± 0.012`), combining ALiBi with nonlinear/gated FFNs lowers mean full-holdout loss by `-0.017` to `-0.022 nats/char` (`1.066` to `1.071` across `r2_08`, `r2_06`, `r2_10`), improving on `r2_03` on all 3 paired seeds—but differences inside that `1.066–1.071` top cluster are smaller than seed spread and peak-LR sensitivity (`~0.007 nats/char`), so no single BPE architecture winner is distinguishable at `n = 3`.

## Matched-schedule 3-seed results & paired per-seed deltas

### 1. Subword BPE (`src/models/bpe.sel`, `V = 512`, `325` full-holdout windows)

*(Note: `01_baseline_lr3e3` and `tiny_local_bpe` are single-seed historical reference rows; architectural deltas are measured against matched-schedule WSD-3 `r2_03`.)*

| Variant ID | Declarative specification | Seeds | Params | Kernels | Warm `ms/step` | Full 325-win (`mean ± std`) | Per-seed (`s0, s1, s2`) | Paired $\Delta$ vs. `r2_03` (`s0, s1, s2`) |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `01_baseline_lr3e3` *(undertuned ref)* | Unmodified `bpe.sel`, cosine `3e-3 -> 0` | single run | 168,576 | 299 | 4.32 | `1.281 [1.241, 1.320]` | `1.281` | — |
| `tiny_local_bpe` *(family-receipt ref)* | Pure-NumPy `f64` (`lr=6e-3`, floor `6e-4`, AdamW, clip) | single run | 168,576 | — | — | `1.129 [1.088, 1.170]` | `1.129` | — |
| `r2_01_r1_champion_wsd_lr6e3` | Unmodified `bpe.sel`, 2-stage WSD `6e-3 >> 1.2e-3` | `3 seeds` | 168,576 | 299 | 4.08 | `1.089 ± 0.013` | `1.096, 1.099, 1.074` | `+0.008, -0.001, -0.002` |
| `r2_03_wsd3_lr8e3` *(WSD-3 control)* | Unmodified `bpe.sel`, `8e-3 >> 2.4e-3 >> 8e-4` | `3 seeds` | 168,576 | 299 | 4.17 | `1.088 ± 0.012` | `1.088, 1.100, 1.076` | `0, 0, 0` (anchor) |
| `r2_05_alibi_relu_wsd3_lr8e3` | WSD-3 + 2-line `alibi` (plain ReLU, drops `posenc`) | `3 seeds` | 164,480 | 293 | 4.34 | `1.079 ± 0.008` | `1.071, 1.085, 1.083` | `-0.018, -0.015, +0.006` |
| `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | WSD-3 + `alibi` + `rms` + `ReLU^2` + `reg_xent` | `3 seeds` | 164,480 | 259 | 4.36 | `1.071 ± 0.004` | `1.071, 1.068, 1.075` | `-0.017, -0.032, -0.002` |
| `r2_06_alibi_relu2_wsd3_lr8e3` | WSD-3 + `alibi` + LayerNorm + `ReLU^2` | `3 seeds` | 164,480 | 295 | 4.49 | `1.068 ± 0.005` | `1.067, 1.064, 1.074` | `-0.022, -0.036, -0.002` |
| `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | WSD-3 + `alibi` + `rms` + iso-param `SwiGLU` (`DHG=170`) | `3 seeds` | 164,780 | 282 | 4.36 | `1.066 ± 0.009` | `1.069, 1.055, 1.073` | `-0.019, -0.044, -0.004` |

What the paired BPE numbers do and do not support at `n = 3`:

- **Supported:** Combining ALiBi + `ReLU^2` or `SwiGLU` (`r2_06`, `r2_08`, `r2_10`) improved over unmodified `bpe.sel` (`r2_03`) on all three seeds (`-0.017` to `-0.022` mean delta) while using `3,796–4,096` fewer parameters.
- **Not distinguishable at `n = 3`:**
  - `r2_08` (`SwiGLU`) minus `r2_06` (`ReLU^2`) across seeds `(0, 1, 2)` is `(+0.003, -0.009, -0.001)` (`mean -0.002`, `paired std 0.006`)—a tie within noise.
  - `r2_05` (ALiBi with plain ReLU) reverses sign on `seed = 2` (`+0.006` vs. `r2_03`).
  - Spread differences across 3 seeds (`F_{0.95}(2, 2) = 19.0`) do not reach `p < 0.05`.

### 2. Raw character transfer (`src/models/char.sel`, `V = 65`, `797` full-holdout windows)

| Variant ID on `src/models/char.sel` | Seeds | Params | Warm `ms/step` | 128-win (`mean ± std`) | Full 797-win (`mean ± std`) | Per-seed (`s0, s1, s2`) | Paired $\Delta$ vs. `r2_03` (`s0, s1, s2`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 4-gram smoothed character counts | deterministic | — | — | `1.353` | `1.353` | — | — |
| `src/models/char.sel` (`f64` AdamW + clip) | single run | 111,360 | — | — | `1.337 [1.304, 1.370]` | `1.337` | — |
| `r2_01_r1_champion_wsd_lr6e3` *(WSD-2)* | `3 seeds` | 111,360 | 4.08 | `1.336 ± 0.011` | `1.317 ± 0.008` | `1.320, 1.323, 1.308` | `-0.006, +0.000, +0.007` |
| `r2_03_wsd3_lr8e3` *(WSD-3 control)* | `3 seeds` | 111,360 | 3.85 | `1.335 ± 0.012` | `1.317 ± 0.014` | `1.326, 1.323, 1.301` | `0, 0, 0` (anchor) |
| `r2_06_alibi_relu2_wsd3_lr8e3` | `3 seeds` | 107,264 | 4.07 | `1.288 ± 0.003` | `1.267 ± 0.002` | `1.268, 1.267, 1.265` | `-0.058, -0.056, -0.036` |
| `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | `3 seeds` | 107,564 | 4.14 | `1.273 ± 0.009` | `1.252 ± 0.005` | `1.257, 1.247, 1.252` | `-0.070, -0.076, -0.049` |

## The declarative `.sel` & `via` edits (and harness LoC accounting)

Each literature variant modifies [`src/models/bpe.sel`](../../src/models/bpe.sel) or [`src/models/char.sel`](../../src/models/char.sel) in 1 to 3 lines:

1. **Piecewise `>>` WSD schedule (0 model lines):**
   ```sel
   fit via adam(0.008, 578) >> adam(0.0024, 153) >> adam(0.0008, 119) batch 24 warmup 51 measure 128
   ```
2. **ALiBi relative-distance attention (2 `.sel` lines, `-4,096` weights):**
   ```sel
   slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
   alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])
   ```
3. **`RMSNorm`, Primer `ReLU^2`, and iso-parameter `SwiGLU` (1–2 `.sel` lines; `-45` Metal kernels for `rms`):**
   ```sel
   rms(x)  = x / sqrt(mean(x * x) + 1e-5)
   silu(u) = u * sigmoid(u)

   ffn_relu2(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] =
     map(\x. x + W2 (relu(W1 norm(x) + b1) ^ 2) + b2)

   ffn_swiglu(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
     map(\x. (\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
   ```
4. **Training-only regularized loss (`reg_xent`) & `-21.9%`-parameter tied `codec` (2 `.sel` lines each):**
   ```sel
   reg_xent(z, y) = 0.985 * xent(z, y) + 0.015 * (logsumexp(z) - mean(z)) + 1e-4 * (logsumexp(z) ^ 2)
   codec(v, dm, body) ? Em[v, dm] = \x. map(\h. Em rms(h)) (body Em[x])
   ```

In this repository, [`experiments/sweep_sel2metal.py`](../../experiments/sweep_sel2metal.py) (`~1,400` lines) generates the 12 `.sel` variants from Python templates and includes a ~115-line `forward_variant_numpy` referee. Editing a standalone `.sel` file directly (`sel2metal run model.sel fit tail_loss`) requires zero Python edits and is checked automatically against `sel2metal --backend cpu` (`Accelerate` `float64`) / `metal-df64`; a matched line-count and speed comparison against MLX / PyTorch MPS on the same `r2_08` edit is scheduled for Phase 4.

## Methodological limitations of the `tiny` sweeps (to address on Rung `A0`)

1. **Learning rate is confounded with architecture.** Most Round-2 variants ran at fixed peak LR `8e-3`, while raising `ALiBi + RMSNorm + ReLU^2` from `8e-3` (`r2_07`, `1.074`) to `1e-2` (`r2_09`, `1.066`, single runs) moved loss by `-0.007 nats/char`. Ranking architectures requires a per-variant peak-LR sweep.
2. **Variant selection and reporting shared one held-out split (`Dte`).** All 25 BPE runs were evaluated on the same `25,555`-character held-out split (`325` windows). Rung `A0` must split held-out data into disjoint **`val`** (for selection) and **`test`** (evaluated once on locked finalists).
3. **Small multi-pass regime (`230 KB` read `5.7–13.7` times).** Positional-bias and regularization gains in small multi-epoch regimes must be re-tested under single-pass training on Rung `A0` (`17.2M` characters).
4. **Custom first-order optimizer rules (`via rule(step)`) are not yet fused on GPU.** Forward models, objectives, and `>>` stage schedules in `.sel` run on Metal today, whereas custom optimizer step rules (`via rule(step)`) dispatch per-parameter host graphs without step-index schedule hooks ([`docs/PLAN.md`](../../docs/PLAN.md) gap row 5).

## Single-seed reference tables (`seed = 0`, single runs, Apple M3 Ultra `metal-f32`)

### Round 2 BPE 12-variant matrix (`seed = 0`, single run per row, `V = 512`)

| Rank | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail `[95% CI]` (`nats/c`) | Full-hold `bpc` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 4.40 | 1.085 | `1.066 [1.026, 1.109]` | 1.539 |
| 2 | `r2_06_alibi_relu2_wsd3_lr8e3` | `alibi_relu2` | `fan_in` | 164,480 | 295 | 4.80 | 1.085 | `1.066 [1.024, 1.110]` | 1.539 |
| 3 | `r2_12_alibi_rmsnorm_swiglu_batch16_wsd3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 5.09 | 1.086 | `1.068 [1.025, 1.113]` | 1.541 |
| 4 | `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 4.74 | 1.091 | `1.069 [1.027, 1.114]` | 1.543 |
| 5 | `r2_05_alibi_relu_wsd3_lr8e3` | `alibi_relu` | `fan_in` | 164,480 | 293 | 4.74 | 1.099 | `1.071 [1.026, 1.116]` | 1.544 |
| 6 | `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | `alibi_rmsnorm_relu2_regxent` | `fan_in` | 164,480 | 259 | 4.67 | 1.090 | `1.071 [1.027, 1.114]` | 1.545 |
| 7 | `r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 8.11 | 1.096 | `1.074 [1.029, 1.120]` | 1.549 |
| 8 | `r2_11_alibi_tied_relu2_wsd3_lr8e3` | `alibi_tied_relu2` | `res_scaled` | 131,712 | 254 | 7.17 | 1.096 | `1.075 [1.034, 1.118]` | 1.551 |
| 9 | `r2_03_wsd3_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.18 | 1.108 | `1.088 [1.050, 1.126]` | 1.570 |
| 10 | `r2_01_r1_champion_wsd_lr6e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 4.06 | 1.122 | `1.096 [1.057, 1.135]` | 1.581 |
| 11 | `r2_04_relu2_fanin_wsd3_lr8e3` | `relu2` | `fan_in` | 168,576 | 301 | 5.19 | 1.117 | `1.096 [1.056, 1.135]` | 1.581 |
| 12 | `r2_02_cosine_floor_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.95 | 1.130 | `1.110 [1.071, 1.148]` | 1.601 |

### Round 1 BPE 13-variant matrix (`seed = 0`, single run per row, `V = 512`)

| Rank | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail `[95% CI]` (`nats/c`) | Full-hold `bpc` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `06_wsd_two_stage` | `baseline` | `fan_in` | 168,576 | 299 | 4.01 | 1.122 | `1.096 [1.057, 1.135]` | 1.581 |
| 2 | `04_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.98 | 1.136 | `1.117 [1.079, 1.155]` | 1.611 |
| 3 | `09_relu2_primer` | `relu2` | `depth_mup` | 168,576 | 301 | 4.04 | 1.146 | `1.126 [1.083, 1.169]` | 1.624 |
| 4 | `07_small_batch16_eq_tokens` | `baseline` | `fan_in` | 168,576 | 299 | 5.46 | 1.156 | `1.133 [1.092, 1.171]` | 1.634 |
| 5 | `05_warmup12pct_lr6e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.53 | 1.162 | `1.138 [1.096, 1.179]` | 1.642 |
| 6 | `03_lr6e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.99 | 1.161 | `1.142 [1.101, 1.182]` | 1.647 |
| 7 | `10_silu_ffn` | `silu` | `depth_mup` | 168,576 | 301 | 4.61 | 1.174 | `1.151 [1.110, 1.191]` | 1.660 |
| 8 | `08_depth_scaled_init` | `baseline` | `depth_mup` | 168,576 | 299 | 4.01 | 1.175 | `1.157 [1.117, 1.196]` | 1.669 |
| 9 | `12_combined_qknorm_silu` | `qknorm_silu` | `depth_mup` | 168,584 | 357 | 4.32 | 1.183 | `1.160 [1.119, 1.202]` | 1.674 |
| 10 | `02_lr5e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.96 | 1.187 | `1.167 [1.128, 1.205]` | 1.684 |
| 11 | `13_combined_qknorm_relu2` | `qknorm_relu2` | `depth_mup` | 168,584 | 357 | 7.70 | 1.193 | `1.177 [1.137, 1.216]` | 1.698 |
| 12 | `11_qknorm_lr1e2` | `qknorm` | `depth_mup` | 168,584 | 355 | 7.74 | 1.214 | `1.187 [1.146, 1.228]` | 1.713 |
| 13 | `01_baseline_lr3e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 4.32 | 1.302 | `1.281 [1.241, 1.320]` | 1.848 |

## Reproducing the 55-run suite & figure

```sh
python3 experiments/sweep_sel2metal.py --round 1 --suite all --verify-numpy --out artifacts/sweeps/sel2metal_all
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy --out artifacts/sweeps/sel2metal_round2
python3 experiments/sweep_sel2metal.py --only r2_02,r2_05,r2_09,r2_11,r2_12 --verify-numpy --out artifacts/sweeps/sel2metal_round2_ext
python3 experiments/sweep_sel2metal.py --only r2_01,r2_03,r2_05,r2_06,r2_08,r2_10 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_round2_3seed
python3 experiments/sweep_sel2metal.py --model char --only r2_01,r2_03,r2_06,r2_08 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_char_transfer
python3 experiments/plot_prototyping.py
```

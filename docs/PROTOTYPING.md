# Preliminary: Algorithmic Prototyping in Selection Calculus

Status: **preliminary** (`tiny` rung complete across **55 Apple M3 Ultra `metal-f32` runs**: 25 Round-1 & Round-2 configurations, `n = 3` seeds `0..2` on key variants, and `n = 3` cross-tokenizer transfer onto `models/char.sel`), 2026-12-21.
Labeled preliminary pending single-pass scale-up on **Rung `A0` (`1.4M` weights, `17.2M` TinyStories characters)** with disjoint `val` / `test` splits and per-variant peak-LR sweeps before changing any canonical `models/` Ladder A program or recording an upstream note in `sel`.

## Scope: what is being tested (and what is not)

In [`sel`](https://github.com/tjamescouch/sel), `examples/files/zoo` (nine post-training objectives in ~100 lines) and `examples/files/denoise` (five variational denoisers in 30 lines) advance **the one-line-edit thesis**: closely related algorithms in a mathematical family should differ by the one or two lines of mathematics where their derivations diverge, rather than hundreds of lines of framework plumbing.

Every architectural and schedule mechanism evaluated in this document—piecewise warmup-stable-decay (`WSD`), ALiBi relative-distance attention, Primer squared-ReLU (`ReLU^2`), `RMSNorm`, `SwiGLU`, `QK-Norm`, tied input/output embeddings (`codec`), and label-smoothed + logit-Z-loss cross-entropy (`reg_xent`)—is **already published in the literature**. Nothing here claims to invent a new ML mechanism. Instead, this study tests a **compiler and prototyping-loop claim**:

> Can published transformer variations and their combinations be expressed as 1-to-3-line mathematical edits on a one-page `.sel` program and lowered end-to-end to deterministic Apple Silicon Metal compute shaders by `sel2metal`—with **zero compiler, autodiff, or Metal codegen edits**, ~4-second iteration times, and exact `float64` referee checks—to run rapid ablations on real text?

## Headline findings: tooling vs. empirical ML signal

Separating **tooling invariants**, **schedule tuning**, and **matched-schedule architectural deltas** across the 55 runs (`229,854` training characters, `25,555` held-out characters, `850` base steps, `B = 24`, `L = 64` on Apple M3 Ultra `metal-f32`) gives three distinct conclusions:

![Preliminary: Prototyping published transformer variants in Selection Calculus](../figures/sel_prototyping_preliminary.png)

1. **The compiler & referee loop holds without exception.**
   - **Zero compiler edits:** All 12 `.sel` architectures compiled through `sel2metal`'s Ranked Tensor SSA, reverse-mode VJP (`autodiff.cpp`), and Metal shader emitter (`msl_codegen.cpp`) with **0 C++ lines modified** (`254–357` Metal kernels emitted in `20–30 ms`).
   - **Fast, bit-exact GPU execution:** Warm 850-step Metal `f32` runs took **`3.24–4.08 s`** (`3.8–4.8 ms/step`). Re-running `seed = 0` across independent sweep invocations reproduced terminal losses to all 16 IEEE-754 digits (e.g., `1.0664722515739713` on `r2_06`).
   - **55/55 independent `float64` referee checks passing:** Every solved GPU checkpoint matched an independent `float64` NumPy forward pass within **`5.71e-7` nats/char** (`\lt 10^{-10}` on CPU `float64` across all 12 architectures in `tests/test_bigbabytalk.py`).
2. **On raw characters (`models/char.sel`, `V = 65`, `5.68` passes), matched-schedule `.sel` edits produce a clean, unambiguous win (`-0.050` to `-0.065` nats/char).**
   - Under the exact same 3-stage WSD schedule (`r2_03`, `1.3166 ± 0.0138` across `seeds = 0, 1, 2` on all `797` strided holdout windows), `ALiBi + ReLU^2` (`r2_06`, `107,264` params, `-4,096` weights) drops loss to **`1.2667 ± 0.0016`** (per-seed range `1.2651..1.2684`, **`-0.0499` nats/char**), and `ALiBi + RMSNorm + SwiGLU` (`r2_08`, `107,564` params, `-3,796` weights) drops loss to **`1.2516 ± 0.0050`** (per-seed range `1.2467..1.2566`, **`-0.0650` nats/char** below WSD-3 and **`-0.0853` nats/char** below `README.md`'s `1.3369` receipt). Every seed of both variants beats every seed of both unmodified controls by `0.036` to `0.076` nats/char.
3. **On subword BPE (`models/bpe.sel`, `V = 512`, `13.69` passes), schedule tuning accounts for most of the gain over Round-1's `lr = 3e-3` baseline, and the top architectural variants tie within `n = 3` seed noise.**
   - Raising LR and switching unmodified `bpe.sel` from single-stage cosine `3e-3` (`01_baseline_lr3e3`, `1.2811`) to WSD (`r2_01` `1.0894 ± 0.0134`; `r2_03` `1.0881 ± 0.0117`) accounts for **`-0.1930` nats/char**.
   - Relative to the matched-schedule WSD-3 control (`1.0881 ± 0.0117`), combining ALiBi with nonlinear/gated FFNs lowers mean full-holdout loss by **`-0.0170` to `-0.0223` nats/char** (`1.0658` to `1.0712` across `r2_08`, `r2_06`, `r2_10`), beating `r2_03` on all 3 paired seeds—**but** individual steps inside that `1.066–1.071` top cluster are smaller than seed-to-seed variance and peak-LR sensitivity (`~0.007` nats/char), so **no single BPE architecture winner can be crowned at `n = 3`**.

## Matched-schedule 3-seed results & paired per-seed deltas

### 1. Subword BPE (`models/bpe.sel`, `V = 512`, `325` full-holdout windows, `seeds = 0, 1, 2`)

*(Note: `01_baseline_lr3e3` and `README.md` `tiny_local_bpe` are shown below solely as historical reference points; architectural deltas are measured strictly against the matched-schedule WSD-3 control `r2_03`.)*

| Variant ID | Declarative specification | Params | Kernels | Warm `ms/step` | Full 325-win (`mean ± std`) | Per-seed (`s0, s1, s2`) | Paired $\Delta$ vs. `r2_03` (`s0, s1, s2`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `01_baseline_lr3e3` *(undertuned ref)* | Unmodified `bpe.sel`, cosine `3e-3 -> 0` (`seed=0`) | 168,576 | 299 | 4.32 | `1.2811` | `1.2811` | — |
| `tiny_local_bpe` *(`README` ref)* | Pure-NumPy `f64` (`lr=6e-3`, floor `6e-4`, AdamW, clip) | 168,576 | — | — | `1.1288` | `1.1288` | — |
| `r2_01_r1_champion_wsd_lr6e3` | Unmodified `bpe.sel`, 2-stage WSD `6e-3 >> 1.2e-3` | 168,576 | 299 | 4.08 | `1.0894 ± 0.0134` | `1.0957, 1.0986, 1.0740` | `+0.0075, -0.0012, -0.0024` |
| `r2_03_wsd3_lr8e3` *(WSD-3 control)* | Unmodified `bpe.sel`, `8e-3 >> 2.4e-3 >> 8e-4` | 168,576 | 299 | 4.17 | `1.0881 ± 0.0117` | `1.0882, 1.0998, 1.0764` | `0, 0, 0` (anchor) |
| `r2_05_alibi_relu_wsd3_lr8e3` | WSD-3 + 2-line `alibi` (plain ReLU, drops `posenc`) | 164,480 | 293 | 4.34 | `1.0794 ± 0.0078` | `1.0705, 1.0851, 1.0827` | `-0.0177, -0.0146, +0.0062` |
| `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | WSD-3 + `alibi` + `rms` + `ReLU^2` + `reg_xent` | 164,480 | 259 | 4.36 | `1.0712 ± 0.0035` | `1.0708, 1.0678, 1.0748` | `-0.0174, -0.0320, -0.0016` |
| `r2_06_alibi_relu2_wsd3_lr8e3` | WSD-3 + `alibi` + LayerNorm + `ReLU^2` | 164,480 | 295 | 4.49 | `1.0682 ± 0.0052` | `1.0665, 1.0641, 1.0741` | `-0.0217, -0.0356, -0.0023` |
| `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | WSD-3 + `alibi` + `rms` + iso-param `SwiGLU` (`DHG=170`) | 164,780 | 282 | 4.36 | `1.0658 ± 0.0091` | `1.0693, 1.0554, 1.0727` | `-0.0189, -0.0443, -0.0038` |

What the paired BPE numbers do and do not support at `n = 3`:

- **Supported:** Combining ALiBi + `ReLU^2` or `SwiGLU` (`r2_06`, `r2_08`, `r2_10`) improved over unmodified `bpe.sel` (`r2_03`) on all three seeds (`-0.017` to `-0.022` mean delta) while using `3,796–4,096` fewer parameters.
- **Not distinguishable at `n = 3`:**
  - `r2_08` (`SwiGLU`) minus `r2_06` (`ReLU^2`) across seeds `(0, 1, 2)` is `(+0.0028, -0.0087, -0.0014)` (`mean -0.0024`, `paired std 0.0058`)—a statistical tie.
  - `r2_05` (ALiBi with plain ReLU) reverses sign on `seed = 2` (`+0.0062` vs. `r2_03`), so ALiBi's standalone BPE contribution without `ReLU^2`/`SwiGLU` is noisy at `n = 3`.
  - Apparent spread differences across 3 seeds (e.g., `r2_10` sample std `0.0035` vs. `r2_01` `0.0134`, variance ratio `14.4` on `(2, 2)` degrees of freedom vs. `F_{0.95}(2, 2) = 19.0`) are descriptive only and do not reach `p < 0.05`.

### 2. Raw character transfer (`models/char.sel`, `V = 65`, `797` full-holdout windows, `seeds = 0, 1, 2`)

| Variant ID on `models/char.sel` | Params | Warm `ms/step` | 128-win (`mean ± std`) | Full 797-win (`mean ± std`) | Per-seed (`s0, s1, s2`) | Paired $\Delta$ vs. `r2_03` (`s0, s1, s2`) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 4-gram smoothed character counts | — | — | `1.3529` | `1.3529` | — | — |
| `README.md` `models/char.sel` (`f64` AdamW + clip) | 111,360 | — | — | `1.3369` | `1.3369` | — |
| `r2_01_r1_champion_wsd_lr6e3` *(WSD-2)* | 111,360 | 4.08 | `1.3356 ± 0.0106` | `1.3170 ± 0.0076` | `1.3202, 1.3225, 1.3083` | `-0.0062, +0.0000, +0.0074` |
| `r2_03_wsd3_lr8e3` *(WSD-3 control)* | 111,360 | 3.85 | `1.3352 ± 0.0119` | `1.3166 ± 0.0138` | `1.3264, 1.3225, 1.3009` | `0, 0, 0` (anchor) |
| `r2_06_alibi_relu2_wsd3_lr8e3` | 107,264 | 4.07 | `1.2881 ± 0.0029` | `1.2667 ± 0.0016` | `1.2684, 1.2668, 1.2651` | `-0.0581, -0.0557, -0.0358` |
| `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | 107,564 | 4.14 | `1.2729 ± 0.0086` | `1.2516 ± 0.0050` | `1.2566, 1.2467, 1.2516` | `-0.0698, -0.0758, -0.0493` |

On raw characters (`L = 64` characters rather than `~154` BPE characters, and `5.68` passes rather than `13.69`), the architectural signal is roughly `3x` larger (`-0.050` to `-0.065` nats/char) and strictly negative on every seed, while 2-stage vs. 3-stage WSD on unmodified `char.sel` remains a tie (`1.3170` vs. `1.3166`).

## The declarative `.sel` & `via` edits (and what `1–3 lines` actually costs)

### Exact mathematical diffs in `.sel`

Each literature variant modifies [`models/bpe.sel`](../models/bpe.sel) or [`models/char.sel`](../models/char.sel) in 1 to 3 lines:

1. **Piecewise `>>` WSD schedule (0 model lines):**
   ```sel
   fit via adam(0.008, 578) >> adam(0.0024, 153) >> adam(0.0008, 119) batch 24 warmup 51 measure 128
   ```
   Holding peak LR before stepwise cooldown beat a smooth `10%` cosine floor at `8e-3` (`r2_02`, `1.1098` on `seed = 0`) by `-0.0215` nats/char on unmodified `bpe.sel`.
2. **ALiBi relative-distance attention (2 `.sel` lines, `-4,096` weights):**
   ```sel
   slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
   alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])
   ```
   *(Mechanistic note: we hypothesize ALiBi helps on `Dtr = windows(Str, L)` partly because random stream offsets give absolute index `i = 0` no fixed story/sentence alignment and partly from its local recency bias, **but** that explanation is untested here—a fixed sinusoidal `posenc` or story-aligned window control is needed to separate shift invariance from parameter reduction and recency bias.)*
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
   On `seed = 0`, tying input/output embeddings (`r2_11`, `131,712` weights, `254` kernels) scored `1.0754` full holdout—ahead of `168,576`-parameter unmodified `bpe.sel` (`1.0882`) with `36,864` fewer weights.

### Accounting honestly for harness & referee lines of code

In this repository, `experiments/sweep_sel2metal.py` (`~1,400` lines) generates the 12 `.sel` variants from Python templates and includes a ~115-line hand-written `forward_variant_numpy` referee covering every variant. Counting honestly:

- **If a researcher had to write a custom NumPy forward pass for every 2-line `.sel` edit**, the true per-variant prototyping cost would be ~15–30 lines of Python plus `.sel`, not 1–3 lines.
- **In normal interactive `.sel` prototyping, zero Python or per-variant referee code is required:** you edit a standalone ~25-line `.sel` file directly (`sel2metal run model.sel fit tail_loss`) and get two independent generic `float64` referees automatically—`sel`'s own reference Python/NumPy AST interpreter (`selection-calculus/sel`) and `sel2metal --backend cpu` (`Accelerate` `float64`) / `metal-df64`. `sweep_sel2metal.py` hand-coded `forward_variant_numpy` solely to satisfy `docs/PLAN.md`'s stricter *"plain NumPy written from the formulas, no SEL"* audit rule across all 55 runs; in day-to-day use, that bespoke NumPy check only needs to be written **once** for a final promoted Ladder A architecture.

## Methodological limitations of the `tiny` sweeps (to fix on Rung `A0`)

1. **Learning rate is confounded with architecture.** Most Round-2 variants were compared at a single fixed peak LR (`8e-3`), yet raising `ALiBi + RMSNorm + ReLU^2` from `lr = 8e-3` (`r2_07`, `1.0737`) to `lr = 1e-2` (`r2_09`, `1.0664`) moved full-holdout BPE loss by **`-0.0073` nats/char**—as large as the gaps between candidate architectures—and unmodified `bpe.sel + WSD-3` was not swept at `1e-2`. Ranking architectures cleanly requires a per-variant peak-LR sweep.
2. **Variant selection and reporting shared one held-out split (`Dte`).** All 25 BPE runs were evaluated on the same `25,555`-character held-out split (`325` windows), meaning `Dte` acted as a validation set rather than an untouched test set. Rung `A0` must split held-out data into disjoint **`val`** (for LR + variant selection) and **`test`** (evaluated once on locked finalists).
3. **Toy multi-pass regime (`230 KB` read `5.7–13.7` times).** Positional-bias and regularization gains in small multi-epoch regimes do not automatically transfer to single-pass training at larger scale. Testing whether the `-0.050` to `-0.065` nats/char `char.sel` gain (and `-0.02` BPE gain) survives single-pass **Rung `A0` (`1.4M` weights, `17.2M` TinyStories characters)** is the decisive next experiment.
4. **Custom first-order optimizer rules (`via rule(step)`) are not yet zero-tax.** Expressing forward models, objectives, and `>>` stage schedules in `.sel` runs at full Metal speed today, whereas custom optimizer step rules (`via rule(step)` for decoupled AdamW, global gradient clipping, Lion/Muon) currently dispatch per-parameter host graphs without step-index schedule hooks (`docs/PLAN.md` gap row 5; `sel2metal/THESIS.md` Stage 3).

## Complete single-seed reference tables (`seed = 0`, Apple M3 Ultra `metal-f32`)

### Round 2 BPE 12-variant matrix (`seed = 0`, `V = 512`)

| Rank (`seed=0` 325-win) | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 4.40 | 1.0849 | 1.0664 | 1.5385 |
| 2 | `r2_06_alibi_relu2_wsd3_lr8e3` | `alibi_relu2` | `fan_in` | 164,480 | 295 | 4.80 | 1.0849 | 1.0665 | 1.5386 |
| 3 | `r2_12_alibi_rmsnorm_swiglu_batch16_wsd3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 5.09 | 1.0859 | 1.0678 | 1.5405 |
| 4 | `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 4.74 | 1.0905 | 1.0693 | 1.5427 |
| 5 | `r2_05_alibi_relu_wsd3_lr8e3` | `alibi_relu` | `fan_in` | 164,480 | 293 | 4.74 | 1.0987 | 1.0705 | 1.5444 |
| 6 | `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | `alibi_rmsnorm_relu2_regxent` | `fan_in` | 164,480 | 259 | 4.67 | 1.0901 | 1.0708 | 1.5449 |
| 7 | `r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 8.11 | 1.0959 | 1.0737 | 1.5491 |
| 8 | `r2_11_alibi_tied_relu2_wsd3_lr8e3` | `alibi_tied_relu2` | `res_scaled` | 131,712 | 254 | 7.17 | 1.0958 | 1.0754 | 1.5514 |
| 9 | `r2_03_wsd3_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.18 | 1.1079 | 1.0882 | 1.5700 |
| 10 | `r2_01_r1_champion_wsd_lr6e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 4.06 | 1.1215 | 1.0957 | 1.5808 |
| 11 | `r2_04_relu2_fanin_wsd3_lr8e3` | `relu2` | `fan_in` | 168,576 | 301 | 5.19 | 1.1168 | 1.0958 | 1.5809 |
| 12 | `r2_02_cosine_floor_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.95 | 1.1302 | 1.1098 | 1.6010 |

### Round 1 BPE 13-variant matrix (`seed = 0`, `V = 512`)

| Rank (`seed=0` 325-win) | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `06_wsd_two_stage` | `baseline` | `fan_in` | 168,576 | 299 | 4.01 | 1.1215 | 1.0957 | 1.5808 |
| 2 | `04_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.98 | 1.1363 | 1.1166 | 1.6109 |
| 3 | `09_relu2_primer` | `relu2` | `depth_mup` | 168,576 | 301 | 4.04 | 1.1461 | 1.1258 | 1.6242 |
| 4 | `07_small_batch16_eq_tokens` | `baseline` | `fan_in` | 168,576 | 299 | 5.46 | 1.1564 | 1.1326 | 1.6340 |
| 5 | `05_warmup12pct_lr6e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.53 | 1.1622 | 1.1380 | 1.6418 |
| 6 | `03_lr6e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.99 | 1.1610 | 1.1418 | 1.6473 |
| 7 | `10_silu_ffn` | `silu` | `depth_mup` | 168,576 | 301 | 4.61 | 1.1743 | 1.1507 | 1.6602 |
| 8 | `08_depth_scaled_init` | `baseline` | `depth_mup` | 168,576 | 299 | 4.01 | 1.1748 | 1.1566 | 1.6687 |
| 9 | `12_combined_qknorm_silu` | `qknorm_silu` | `depth_mup` | 168,584 | 357 | 4.32 | 1.1826 | 1.1603 | 1.6739 |
| 10 | `02_lr5e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.96 | 1.1866 | 1.1675 | 1.6843 |
| 11 | `13_combined_qknorm_relu2` | `qknorm_relu2` | `depth_mup` | 168,584 | 357 | 7.70 | 1.1927 | 1.1769 | 1.6979 |
| 12 | `11_qknorm_lr1e2` | `qknorm` | `depth_mup` | 168,584 | 355 | 7.74 | 1.2136 | 1.1874 | 1.7131 |
| 13 | `01_baseline_lr3e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 4.32 | 1.3024 | 1.2811 | 1.8483 |

## Reproducing the 55-run suite & figure

```sh
python3 experiments/sweep_sel2metal.py --round 1 --suite all --verify-numpy --out artifacts/sweeps/sel2metal_all
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy --out artifacts/sweeps/sel2metal_round2
python3 experiments/sweep_sel2metal.py --only r2_02,r2_05,r2_09,r2_11,r2_12 --verify-numpy --out artifacts/sweeps/sel2metal_round2_ext
python3 experiments/sweep_sel2metal.py --only r2_01,r2_03,r2_05,r2_06,r2_08,r2_10 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_round2_3seed
python3 experiments/sweep_sel2metal.py --model char --only r2_01,r2_03,r2_06,r2_08 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_char_transfer
python3 experiments/plot_prototyping.py
```

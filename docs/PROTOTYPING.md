# Preliminary: Algorithmic Prototyping in Selection Calculus

Status: **preliminary** (`tiny` rung complete across **55 Apple M3 Ultra `metal-f32` runs**: all 25 Round-1 & Round-2 variants, 3-seed error bars `seeds=0..2`, and 3-seed cross-tokenizer transfer onto `models/char.sel`), 2026-12-21.
Labeled preliminary pending single-pass scale-up verification on Rung `A0` (`1.4M` weights, `17.2M` TinyStories characters) before freezing any change into canonical `models/` Ladder A or documenting the closed result upstream in `sel`.

## The question

In [`sel`](https://github.com/tjamescouch/sel), `examples/files/zoo` (nine post-training objectives in ~100 lines) and `examples/files/denoise` (five variational denoisers in 30 lines) advance **the one-line-edit thesis**: closely related algorithms in a mathematical family should differ by the one line of mathematics where their derivations diverge, not by hundreds of lines of imperative plumbing.

Those two examples demonstrate **unification of known textbook methods** on small synthetic problems. This document records the empirical test of a stronger claim:

> Can one-to-three-line edits to a one-page Selection Calculus transformer—compiled end-to-end to standalone Apple Silicon Metal compute shaders by `sel2metal` with **zero compiler, autodiff, or codegen changes**—serve as a fast, trustworthy loop for **discovering** lower-entropy model variants that generalize across seeds and tokenizations on held-out text?

Every experiment below obeys the two rules in [`docs/PLAN.md`](PLAN.md):

1. **The model stays on one readable page.** Hardware, precision, batching, and piecewise learning-rate schedules stay in the `via` line or the compiler; `net` states only mathematics.
2. **An independent referee checks every result.** All **55/55** trained Metal GPU checkpoints across all 12 `.sel` architectures (`43` BPE runs + `12` raw character runs) are re-scored from scratch by an independent pure-NumPy `float64` forward pass (`--verify-numpy`) on both the 128-window sweep subset and 100% of strided held-out windows (`325` windows for BPE; `797` windows for `char`).

## Headline multi-seed & cross-tokenizer summary

Across two rounds on the identical 90/10 split of `babytalk/corpus.txt` (`229,854` training characters, `25,555` held-out characters, `850` base steps, minibatch `B = 24`, window `L = 64` on Apple M3 Ultra `metal-f32`), 1-to-2-line declarative `.sel` and `via` edits produced large, multi-seed generalization gains on **both** `models/bpe.sel` (`V = 512`, `3.15M` chars seen = `13.69` passes) and raw-character `models/char.sel` (`V = 65`, `1.31M` chars seen = `5.68` passes) while **cutting parameter count and Metal kernel count**:

![Preliminary: Algorithmic prototyping in Selection Calculus](../figures/sel_prototyping_preliminary.png)

### 1. Three-seed factorial decomposition on `models/bpe.sel` (`V = 512`, `seeds = 0, 1, 2`)

| Factorial step | Variant ID | Declarative edit over preceding row | Params | Metal kernels | Warm `ms/step` | 128-win tail (`mean ± std`) | Full 325-win holdout (`mean ± std`) | Full-hold `bpc` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Round-1 control (`seed=0`) | `01_baseline_lr3e3` | Unmodified `bpe.sel`, cosine `lr=3e-3` to `0` | 168,576 | 299 | 4.32 | `1.3024` | `1.2811` | 1.8483 |
| Official `README` ref | `tiny_local_bpe` | Pure-NumPy `f64` (`lr=6e-3`, floor `6e-4`, AdamW `wd=0.01`, clip `3.0`) | 168,576 | — | — | `1.1472` | `1.1288` | 1.6284 |
| Round-1 winner (3-seed) | `r2_01_r1_champion_wsd_lr6e3` | Unmodified `bpe.sel`, 2-stage WSD `6e-3 >> 1.2e-3` | 168,576 | 299 | 4.08 | `1.1108 ± 0.0177` | `1.0894 ± 0.0134` | 1.5717 |
| 3-stage `>>` WSD (3-seed) | `r2_03_wsd3_lr8e3` | Unmodified `bpe.sel`, `8e-3 >> 2.4e-3 >> 8e-4` | 168,576 | 299 | 4.17 | `1.1080 ± 0.0102` | `1.0881 ± 0.0117` | 1.5698 |
| + 2-line ALiBi only (3-seed) | `r2_05_alibi_relu_wsd3_lr8e3` | Drop `posenc` (`-4,096` params) for 2-line relative-distance `alibi` (plain ReLU) | 164,480 | 293 | 4.34 | `1.1053 ± 0.0065` | `1.0794 ± 0.0078` | 1.5573 |
| + `reg_xent` + `RMSNorm` + `ReLU^2` (3-seed) | `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | + 1-line `rms` + `relu(...)^2` + 1.5% label smoothing & `1e-4` Z-loss on `Dtr` | 164,480 | 259 | 4.36 | `1.0933 ± 0.0052` | `1.0712 ± 0.0035` | 1.5453 |
| + Primer `ReLU^2` (3-seed) | `r2_06_alibi_relu2_wsd3_lr8e3` | 2-line `alibi` + LayerNorm + `relu(...)^2` | 164,480 | 295 | 4.49 | `1.0911 ± 0.0087` | `1.0682 ± 0.0052` | 1.5411 |
| **+ `RMSNorm` + `SwiGLU` (3-seed #1)** | **`r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3`** | **2-line `alibi` + 1-line `rms` + 2-line iso-param `SwiGLU` (`DHG=170`)** | **164,780** | **282** | **4.36** | **`1.0878 ± 0.0115`** | **`1.0658 ± 0.0091`** | **1.5376** |

### 2. Out-of-regime 3-seed transfer onto raw character modeling (`models/char.sel`, `V = 65`, `797` holdout windows)

To test whether the prototype wins were artifacts of `V = 512` BPE subwords or `13.7`-pass memorization, the top schedules and declarative `.sel` architectures were run unchanged on `models/char.sel` (`V = 65`, `L = 64` raw characters, `5.68` passes over training text, `seeds = 0, 1, 2`):

| Rank | Variant ID on `models/char.sel` | Params | Warm `ms/step` | 128-win tail (`mean ± std`) | Full 797-win holdout (`mean ± std`) | Full-hold `bpc` | vs. WSD control (`797`-win) | vs. `README` `char.sel` (`1.3369`) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| — | 4-gram smoothed character counts | — | — | `1.3529` | `1.3529` | 1.9518 | `+0.0359` | `+0.0160` |
| — | `README.md` `models/char.sel` (`float64` AdamW + clip) | 111,360 | — | — | `1.3369` | 1.9288 | `+0.0199` | `0.0000` |
| 4 | `r2_01_r1_champion_wsd_lr6e3` *(WSD-2 control)* | 111,360 | 4.08 | `1.3356 ± 0.0106` | `1.3170 ± 0.0076` | 1.9000 | `+0.0000` | `−0.0199` |
| 3 | `r2_03_wsd3_lr8e3` *(unmodified `char.sel` + WSD-3)* | 111,360 | 3.85 | `1.3352 ± 0.0119` | `1.3166 ± 0.0138` | 1.8995 | `−0.0004` | `−0.0203` |
| 2 | **`r2_06_alibi_relu2_wsd3_lr8e3`** | **107,264** | **4.07** | **`1.2881 ± 0.0029`** | **`1.2667 ± 0.0016`** | **1.8275** | **`−0.0503`** | **`−0.0702`** |
| 1 | **`r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3`** | **107,564** | **4.14** | **`1.2729 ± 0.0086`** | **`1.2516 ± 0.0050`** | **1.8057** | **`−0.0654`** | **`−0.0853`** |

The ranking transfers **1-to-1** across tokenizations—and the architectural gain is **nearly `3x` larger on raw characters** (`-0.0654` nats/char vs. WSD control; `-0.0853` nats/char / `-0.123` bpc vs. `README.md`'s `1.3369`; `-0.1013` nats/char below the 4-gram count baseline, winning on every seed by more than 8 standard deviations with `3,796` fewer weights).

### 3. Compiler, determinism & referee invariants across all 55 GPU runs

- **Zero compiler edits per architecture:** None of the 12 `.sel` architectures required modifying `sel` or `sel2metal` lowering, reverse-mode VJP (`autodiff.cpp`), or Metal shader emission (`msl_codegen.cpp`).
- **20–30 ms shader compile, 3.3–4.1 s warm GPU runs:** `sel2metal` lowers each 1-page `.sel` variant into `254` to `357` Metal compute kernels in `0.02–0.03 s` and completes `850` warm GPU steps in **`3.24–4.08 s`** (`3.8–4.8 ms/step`) on an Apple M3 Ultra.
- **Bit-exact Metal GPU determinism:** Re-running `seed=0` across independent invocations (`sel2metal_round2` vs. `sel2metal_round2_3seed`) reproduced terminal losses to all 16 IEEE-754 digits (e.g., `r2_06` `1.0664722515739713`, `r2_08` `1.0693080321887907`).
- **55/55 independent float64 NumPy checks passing:** `max |sel2metal_f32 - numpy_f64| = 5.71e-7` nats/char across all 55 GPU runs; on CPU `float64`, `tests/test_bigbabytalk.py` pins all 12 architectures on both `char` and `bpe` to `\lt 10^{-10}` nats/char.

## What each 1-to-3-line `.sel` & `via` mechanism contributed

### 1. Piecewise warmup-stable-cooldown (`>>` stage composition) vs. smooth cosine floor

```sel
fit via adam(0.008, 578) >> adam(0.0024, 153) >> adam(0.0008, 119) batch 24 warmup 51 measure 128
```

Adding a `10%` cosine LR floor (`r2_02`, `opt::min_lr_ratio = 0.10`, `1.1098` full holdout) improved over zero-floor cosine at `8e-3` (`04_lr8e3`, `1.1166`) by `-0.0068` nats/char, confirming that terminal LR starvation hurts. Yet piecewise `>>` WSD (`1.0881 ± 0.0117` for 3-stage WSD-3; `1.0894 ± 0.0134` for 2-stage WSD-2) beat the smooth cosine floor by **`-0.021` nats/char** on unmodified `bpe.sel` because holding peak LR across the first `68–76%` of steps makes far more progress before annealing. Multi-seed testing also clarified that 3-stage vs. 2-stage WSD alone is essentially a tie (`-0.0013` on BPE, `-0.0004` on `char`).

### 2. Shift-invariant ALiBi relative-distance attention (2 `.sel` lines, `-4,096` weights)

```sel
slope[h: 0..NH-1] = 2 ^ (-8 * (h + 1) / NH)
alibi[h, i, j]    = M[i, j] + sqrt(DK) * slope[h] * relu(pos[i] - pos[j])
```

Because `Dtr = windows(Str, L)` samples arbitrary offsets from the stream, learned absolute `posenc(L, DM)` wastes capacity and gradient noise on arbitrary window phase. Across 3 seeds under identical WSD-3 schedules, adding **only** 2-line ALiBi with plain ReLU (`r2_05` vs. `r2_03`) dropped full-holdout BPE loss from `1.0881 -> 1.0794` (`-0.0087` nats/char), shrank cross-seed standard deviation from `0.0117 -> 0.0078`, and removed `4,096` parameters.

### 3. Polynomial & gated FFNs: Primer `ReLU^2` and iso-parameter `SwiGLU` (1 to 2 `.sel` lines)

```sel
silu(u) = u * sigmoid(u)

ffn_relu2(dm, dh) ? W1[dh, dm], b1[dh], W2[dm, dh], b2[dm] =
  map(\x. x + W2 (relu(W1 norm(x) + b1) ^ 2) + b2)

ffn_swiglu(dm, dhg) ? Wg[dhg, dm], bg[dhg], Wu[dhg, dm], bu[dhg], W2[dm, dhg], b2[dm] =
  map(\x. (\nx. x + W2 (silu(Wg nx + bg) * (Wu nx + bu)) + b2) (rms(x)))
```

On top of ALiBi (`1.0794`), squaring the FFN ReLU (`r2_06`) contributed another **`-0.0112` nats/char** (`1.0682 ± 0.0052` on BPE; `-0.0499` over WSD-3 on `char.sel`), while pairing `RMSNorm` with iso-parameter `SwiGLU` at `DHG = 170` (`r2_08`) contributed **`-0.0136` nats/char** on BPE (`1.0658 ± 0.0091`, reaching **`1.0554` / `1.5227` bpc** on `seed=1`) and **`-0.0650` nats/char** over WSD-3 on `char.sel` (`1.2516 ± 0.0050`).

### 4. `RMSNorm` (`-45` Metal kernels) & high-LR tolerance (`lr = 1.0e-2`)

```sel
rms(x) = x / sqrt(mean(x * x) + 1e-5)
```

Dropping LayerNorm's mean-centering pass cuts compiled Metal kernel count from `299` to `254` (`-15.1%`). At `lr = 8e-3`, `ALiBi + RMSNorm + ReLU^2` (`r2_07`, `1.0737`) trailed centering `LayerNorm + ReLU^2` (`r2_06`, `1.0665` on `seed=0`) by `0.0073` nats/char—but raising peak LR to **`1.0e-2`** (`r2_09`, `1.0e-2 >> 3.0e-3 >> 1.0e-3`) dropped `ALiBi + RMSNorm + ReLU^2` right down to **`1.0664` full holdout** (`1.0849` 128-win) at **`4.40 ms/step`** (`3.74 s` total wall time).

### 5. Training-only regularized objective (`reg_xent`) & `-21.9%` tied `codec` embeddings

```sel
reg_xent(z, y) = 0.985 * xent(z, y) + 0.015 * (logsumexp(z) - mean(z)) + 1e-4 * (logsumexp(z) ^ 2)
codec(v, dm, body) ? Em[v, dm] = \x. map(\h. Em rms(h)) (body Em[x])
```

- **Variance compression (`r2_10`):** Adding `1.5%` uniform label smoothing and `10^-4` logit Z-loss on `Dtr` (while scoring exact `xent` on `Dte`) achieved **`1.0712 ± 0.0035`** across 3 seeds—cutting cross-seed standard deviation to nearly one-fourth of the unmodified baseline (`0.0035` vs. `0.0134`).
- **Parameter efficiency (`r2_11`):** Tying input and output token embeddings in one `codec` module cut parameter count by **`21.9%`** (`131,712` vs. `168,576` weights, `254` kernels) while scoring **`1.0754` full holdout** (`1.551` bpc)—beating every `168,576`-parameter unmodified `bpe.sel` run (`1.0881–1.2811`) with `36,864` fewer weights.

## Complete `tiny` rung receipts

### Round 2 BPE single-seed full 12-variant matrix (`seed = 0`, `V = 512`)

| Rank (325-win) | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `r2_09_alibi_rmsnorm_relu2_wsd3_lr1e2` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 4.40 | 1.0849 | **1.0664** | **1.5385** |
| 2 | `r2_06_alibi_relu2_wsd3_lr8e3` | `alibi_relu2` | `fan_in` | 164,480 | 295 | 4.80 | 1.0849 | **1.0665** | **1.5386** |
| 3 | `r2_12_alibi_rmsnorm_swiglu_batch16_wsd3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 5.09 | 1.0859 | **1.0678** | **1.5405** |
| 4 | `r2_08_alibi_rmsnorm_swiglu_wsd3_lr8e3` | `alibi_rmsnorm_swiglu` | `fan_in` | 164,780 | 282 | 4.74 | 1.0905 | **1.0693** | **1.5427** |
| 5 | `r2_05_alibi_relu_wsd3_lr8e3` | `alibi_relu` | `fan_in` | 164,480 | 293 | 4.74 | 1.0987 | 1.0705 | 1.5444 |
| 6 | `r2_10_alibi_rmsnorm_relu2_regxent_wsd3` | `alibi_rmsnorm_relu2_regxent` | `fan_in` | 164,480 | 259 | 4.67 | 1.0901 | 1.0708 | 1.5449 |
| 7 | `r2_07_alibi_rmsnorm_relu2_wsd3_lr8e3` | `alibi_rmsnorm_relu2` | `fan_in` | 164,480 | 254 | 8.11 | 1.0959 | 1.0737 | 1.5491 |
| 8 | `r2_11_alibi_tied_relu2_wsd3_lr8e3` | `alibi_tied_relu2` | `res_scaled` | **131,712** | 254 | 7.17 | 1.0958 | 1.0754 | 1.5514 |
| 9 | `r2_03_wsd3_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 4.18 | 1.1079 | 1.0882 | 1.5700 |
| 10 | `r2_01_r1_champion_wsd_lr6e3` *(control)* | `baseline` | `fan_in` | 168,576 | 299 | 4.06 | 1.1215 | 1.0957 | 1.5808 |
| 11 | `r2_04_relu2_fanin_wsd3_lr8e3` | `relu2` | `fan_in` | 168,576 | 301 | 5.19 | 1.1168 | 1.0958 | 1.5809 |
| 12 | `r2_02_cosine_floor_lr8e3` | `baseline` | `fan_in` | 168,576 | 299 | 3.95 | 1.1302 | 1.1098 | 1.6010 |

### Round 1 BPE full 13-variant matrix (`seed = 0`, `V = 512`)

| Rank (325-win) | Variant ID | Arch | Init | Params | Kernels | `ms/step` | 128-win tail (`nats/c`) | Full 325-win tail (`nats/c`) | Full-hold `bpc` |
| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `06_wsd_two_stage` | `baseline` | `fan_in` | 168,576 | 299 | 4.01 | 1.1215 | **1.0957** | **1.5808** |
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

## Scope boundaries & remaining gate before removing "Preliminary"

1. **What is now closed on the `tiny` rung:** Multi-seed (`seeds = 0, 1, 2`) and cross-tokenizer (`bpe` `V = 512` and `char` `V = 65`) checks confirm that 1-to-3-line declarative `.sel` edits (`ALiBi + RMSNorm + SwiGLU` and `ALiBi + ReLU^2`) consistently outperform unmodified `bpe.sel` and `char.sel` by `-0.024` to `-0.065` nats/char under matched WSD schedules (and by `-0.063` to `-0.085` nats/char over `README.md`'s tuned AdamW + clip receipts) with fewer weights, `3.3–4.1 s` warm GPU runtimes, and `0` compiler edits.
2. **Remaining scale gate (single-pass Rung `A0`):** Both `tiny` workloads are multi-pass (`13.7` passes on BPE, `5.7` passes on `char`) over `229,854` characters. Verifying `r2_08` and `r2_06` against `r2_01` on single-pass **Rung `A0` (`1.4M` weights, `17.2M` TinyStories characters)** is the final check before adopting the winner for Ladder A (`A1`–`A4`) and recording the companion note upstream in `sel`.
3. **Explicit boundary on custom first-order optimizer rules (`via rule(step)`):** While `sel` expresses custom parameter update rules syntactically, `sel2metal` currently dispatches `rule(...)` step graphs per parameter from the host without step-index schedule hooks (`docs/PLAN.md` gap row 5; `sel2metal/THESIS.md` Stage 3). Zero-tax prototyping is claimed today for **forward architectures, objectives, and piecewise `>>` schedules**, whereas zero-tax custom optimizer rules (decoupled AdamW, global L2 gradient clipping, Lion/Muon) remain open Stage-3 compiler work.

## Reproducing the full 55-run suite & figure

```sh
python3 experiments/sweep_sel2metal.py --round 1 --suite all --verify-numpy --out artifacts/sweeps/sel2metal_all
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy --out artifacts/sweeps/sel2metal_round2
python3 experiments/sweep_sel2metal.py --only r2_02,r2_05,r2_09,r2_11,r2_12 --verify-numpy --out artifacts/sweeps/sel2metal_round2_ext
python3 experiments/sweep_sel2metal.py --only r2_01,r2_03,r2_05,r2_06,r2_08,r2_10 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_round2_3seed
python3 experiments/sweep_sel2metal.py --model char --only r2_01,r2_03,r2_06,r2_08 --seeds 0,1,2 --verify-numpy --out artifacts/sweeps/sel2metal_char_transfer
python3 experiments/plot_prototyping.py
```

# Closing the loop down to silicon (`taught.sel` to Q5.11 `talk_lm.v`)

[babytalk](https://github.com/tjamescouch/babytalk) synthesizes an entire
34,112-weight, 1-layer causal transformer (`talk_lm.v`: $L = 16, d_m = 64,
d_k = 32, d_h = 128, V = 65$) into all-32-bit fixed-point **`Q5.11` Verilog**
— causal attention with LUT softmax and a 32-step restoring divider, ReLU FFN,
exact variance + one-step Newton `rsqrt` LayerNorm, output projection, and a
16-bit LFSR Gumbel-max autoregressive sampler.

[`models/taught.sel`](../../models/taught.sel) closes the loop from
`bigbabytalk`'s multi-layer Metal models back down into that exact hardware
datapath with **zero RTL edits**.

```math
\hat\theta_{\mathrm{taught}} \;=\; \arg\min_{\theta}\ \mathbb{E}_{(x,\,y,\,p) \sim D_{\mathrm{tr}}}\ \frac{1}{L}\sum_{i=0}^{L-1}\Big(\tfrac{1}{2}\,\mathrm{xent}\big(\mathrm{net}_\theta(x)_i,\, y_i\big) \;+\; \tfrac{1}{2}\,\mathrm{soft\_xent}\big(\mathrm{net}_\theta(x)_i,\, p_i\big)\Big)
```

```sh
python3 -m bigbabytalk compile-metal --model taught --precision df64 --out artifacts/metal/taught_df64.metal
python3 experiments/plot_results_gallery.py
```

<img src="silicon.png" width="880" alt="Soft distillation from a 2-layer char.sel teacher into babytalk's 34,112-weight Q5.11 talk_lm.v Verilog chip and Lattice ECP5 resource utilization">

## 1. Soft distillation in two lines of `.sel`

Keeping the student's `net` identical to `babytalk`'s 1-layer post-norm geometry
(`34,112` weights) and adding `soft_xent(logits, p)` against a 2-layer, 4-head,
64-character-context teacher (`111,360` weights, `1.313 nats/char` strided tail):

```sel
soft_xent(logits, p) = lse[c] logits[c] - p . logits

taught = @ E[(x, y, p) ~ Dtr] +[i] (0.5 xent(net(x)[i], y[i]) + 0.5 soft_xent(net(x)[i], p[i])) / L
taught via adam(0.01, 4000) batch 64
```

| Model & datapath on TinyStories-297 (`Dte`) | Parameters | Context | Held-out `Dte` ($\mathrm{nats/char}$ / $\mathrm{bpc}$) | `Q5.11` integer parity |
| --- | ---: | ---: | ---: | --- |
| 1-gram `mumble` | `65` | `1` char | `3.044` / `4.392` | — |
| 2-gram `parrot` (`parrot_post.v` / `parrot_pre.v`) | `4,225` | `1` char | `2.298` / `3.315` | Bit-exact in Icarus & `owaveform` |
| 1-layer `talk` (hard labels `xent` only) | `34,112` | `16` chars | `1.483` / `2.140` | Baseline `talk_lm_w.hex` |
| **`models/taught.sel` (`float64` student)** | **`34,112`** | **`16` chars** | **`1.430` / `2.063`** (`-0.053`) | — |
| **`models/taught.sel` (`Q5.11` `taught_lm_w.hex`)** | **`34,112`** | **`16` chars** | **`1.430` / `2.063`** (`-0.053`) | **`97.0%` top-1 match, `0` saturation rails** |
| 2-layer `models/char.sel` teacher | `111,360` | `64` chars | `1.313` / `1.894` *(strided tail)* | — |

Exporting the solved `taught.sel` witness to `Q5.11` fixed-point (`taught_lm_w.hex`)
preserves the entire **`-0.053 nats/char`** gain in integer hardware arithmetic
and loads straight into **unmodified `talk_lm.v`**.

## 2. Three-referee RTL equivalence & Lattice ECP5 synthesis

Across **40 autoregressive characters** (`5,037,803` clock cycles, `50,378,035`
simulation units), three independent executors agree **byte for byte**:

1. `qref.py` — pure-Python all-32-bit `Q5.11` integer reference datapath,
2. [Icarus Verilog](https://steveicarus.github.io/iverilog/) (`iverilog` / `vvp`), and
3. [`owaveform`](https://github.com/tjamescouch/owaveform) (`sim_lm.mjs` + multi-module Yosys ECP5 synthesis).

Synthesizing all `babytalk` RTL designs against Lattice ECP5 (`LFE5U-25F`:
`24,288` `LUT4`, `28` `MULT18X18D` DSP blocks) in Yosys fits both `parrot` chips
and `talk_lm.v` onto a single `$25`-class FPGA (`26 / 28` `MULT18X18D` slices
unshared, reducible to `4 / 28` DSPs by sharing the active FSM state's
multiplier).

## The checks

- **`df64` Metal shader emission:** `tests/test_bigbabytalk.py` compiles
  `models/taught.sel` through `sel2metal` in both `f32` and Knuth double-float
  `df64` (`struct df64 { float hi; float lo; }`) and verifies forward/loss parity.
- **Zero-overflow `Q5.11` audit:** `97.0%` top-1 logit agreement against
  `float64` across held-out contexts with `0` fixed-point saturation rails hit.

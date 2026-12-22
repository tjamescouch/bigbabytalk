# The `bigbabytalk` results gallery

Every model in [`bigbabytalk`](../README.md) is a single page of
[Selection Calculus (`sel`)](https://github.com/tjamescouch/sel), compiled
straight to Apple Silicon Metal compute shaders by
[`sel2metal`](https://github.com/tjamescouch/sel2metal) and scored on one
honest yardstick: **held-out nats per character** ($\mathrm{bpc} = \ell / \ln 2$),
re-verified in an independent `float64` NumPy forward pass
([`bigbabytalk/reference.py`](../bigbabytalk/reference.py)).

Each folder below is self-contained — its `.sel` formulation, reproduction
command, co-located figure(s), independent checks, and full quantitative
tables. Synthetic children's prose ([TinyStories](https://arxiv.org/abs/2305.07759))
and 100%-human dialogue (`Standard Ebooks` CC0 plays, `OpenAssistant/oasst2`,
`SimpleWiki` + `Dolly-15k`) are kept on strictly separate tracks.

```sh
python3 experiments/plot_results_gallery.py --all
```

## At a glance

Eight empirical studies from `255 KB` character tokenization up to `2.20B`-character
scaling, 100%-human theatrical and assistant dialogue, live continual GRPO, and
Q5.11 Verilog distillation. Click any tile for the math, receipts, and story.

<table>
<tr>
<td align="center" width="210"><a href="tokenizer/README.md"><img src="tokenizer/tokenizer.png" width="195"><br><sub><b>tokenizer</b> · char.sel vs. bpe.sel</sub></a></td>
<td align="center" width="210"><a href="ladder/README.md"><img src="ladder/ladder.png" width="195"><br><sub><b>ladder</b> · 2.23 GB TinyStories</sub></a></td>
<td align="center" width="210"><a href="prototyping/README.md"><img src="prototyping/prototyping.png" width="195"><br><sub><b>prototyping</b> · 55-run .sel ablations</sub></a></td>
<td align="center" width="210"><a href="epochs/README.md"><img src="epochs/epochs.png" width="195"><br><sub><b>epochs</b> · 45x passes vs. fresh text</sub></a></td>
</tr>
<tr>
<td align="center" width="210"><a href="plays/README.md"><img src="plays/plays.png" width="195"><br><sub><b>plays</b> · 113 CC0 drama plays</sub></a></td>
<td align="center" width="210"><a href="oasst2/README.md"><img src="oasst2/oasst2.png" width="195"><br><sub><b>oasst2</b> · human trees &amp; 70M max</sub></a></td>
<td align="center" width="210"><a href="grpo/README.md"><img src="grpo/grpo.png" width="195"><br><sub><b>grpo</b> · continual live-chat RL</sub></a></td>
<td align="center" width="210"><a href="silicon/README.md"><img src="silicon/silicon.png" width="195"><br><sub><b>silicon</b> · taught.sel to talk_lm.v</sub></a></td>
</tr>
</table>

Jump to:
[Synthetic prose & architecture](#synthetic-prose-and-architecture) ·
[100%-human dialogue & continual RL](#100-human-dialogue-and-continual-rl) ·
[Down to silicon](#down-to-silicon)

---

## Synthetic prose and architecture

| Study | Model & scale | Headline result (`float64` referee) | What it tests |
| --- | --- | --- | --- |
| [`tokenizer/`](tokenizer/README.md) | [`models/char.sel`](../models/char.sel) vs. [`models/bpe.sel`](../models/bpe.sel) | `1.3369 -> 1.1288 nats/c` (`tiny`); `0.7170 -> 0.5542 nats/c` (`A1`) | Packing `2.41–3.94` chars/token eliminates the spelling tax and looks ~4x farther back at equal attention FLOPs |
| [`ladder/`](ladder/README.md) | `bpe.sel` (`2.93M`–`84.3M` weights, `L=128`) | **`0.3599 nats/c` (`0.5193 bpc`)** across `2.20B` chars (`A2_5M`; `A2_20M` & `A2_80M` live) | Leak-filtered `2.23 GB` TinyStories single-pass scaling past `1..4`-gram tables and Shannon's `0.60 bpc` general-English bound |
| [`prototyping/`](prototyping/README.md) | 12 `.sel` variants (`55` M3 Ultra GPU runs) | `-0.1930 nats/c` from `>>` WSD; **`-0.0650 nats/c`** on `char.sel` from `r2_08` | 1-to-3-line `.sel` edits (`ALiBi`, `RMSNorm`, `ReLU^2`, `SwiGLU`, `codec`) lowered to Metal with zero C++ compiler changes |
| [`epochs/`](epochs/README.md) | `r2_08` (`2.17M` weights, `1 hr` on M3 Ultra) | `0.4793 nats/c` (`45.2x` on `22.5 MB`) vs. **`0.4235 nats/c`** (`2.41x` on `400 MB`) | Why fresh data beats 45 epochs, and unseen-split greedy LZ77 proof that `0.61 bpc` samples stock GPT-4 clauses rather than memorized stories |

---

## 100%-human dialogue and continual RL

Real human dialogue carries more than twice the per-character entropy of
synthetic TinyStories (`~1.0–1.2 nats/char` vs. `0.36–0.42 nats/char`). All
LLM-distilled datasets (`allenai/soda`, `smoltalk`) and `NC`-restricted drama
corpora (`DraCor` `CC BY-NC`) are excluded.

| Study | Model & corpus | Headline result (`float64` referee) | What it tests |
| --- | --- | --- | --- |
| [`plays/`](plays/README.md) | `r2_08` `large` (`4.20M` weights) on `113` CC0 plays | **`val = 1.1647 nats/c` (`1.680 bpc`)** @ `2.71x` passes (`03:48`); `0% >= 48c` verbatim | Programmatically verified `CC0-1.0` Standard Ebooks Drama (`41,717` dialogue blocks): expressive theatrical dialogue with zero RLHF boilerplate and `100%` novel 32-grams |
| [`oasst2/`](oasst2/README.md) | `r2_08` `large` (`4.20M`) & `max` (`70.04M` weights) | **`val = 1.0049 nats/c`** (`oasst2` @ `8.1x`); **`val = 0.9889` / `test = 1.0283`** (`70M` `simplewiki`) | Multi-epoch generalization elbow (`8.1x` vs. `45.2x` passes) on `4,768` human conversation trees + single-pass `70M`-weight scaling |
| [`grpo/`](grpo/README.md) | [`models/grpo.sel`](../models/grpo.sel) on `r2_08` (`4.20M` weights) | Live GPU update `kl = 0.0013`, validation-gated rollback, contextual `(u_t, a_t, u_{t+1})` probe | Continual critic-free clipped GRPO + Schulman reverse-KL + SFT anchor replay driven by user-prediction F1 and contextual human reaction dynamics |

---

## Down to silicon

| Study | Student & target | Headline result | What it tests |
| --- | --- | --- | --- |
| [`silicon/`](silicon/README.md) | [`models/taught.sel`](../models/taught.sel) (`34,112` weights, `L=16`) | **`1.483 -> 1.430 nats/c`** in both `float64` & `Q5.11` (`97.0%` top-1 parity, `26/28` ECP5 DSPs) | `0.5 xent + 0.5 soft_xent` distillation exported to Q5.11 hex and verified byte-for-byte on unmodified `talk_lm.v` across `qref.py`, Icarus Verilog, and [`owaveform`](https://github.com/tjamescouch/owaveform) |

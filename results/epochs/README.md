# Repetition vs. fresh prose on TinyStories (`2,167,552` weights, single runs)

Training the same `2,167,552`-weight `r2_08` (`ALiBi + RMSNorm + SwiGLU`,
`preset=medium`: $L = 192, d_m = 192, N_H = 4, N_L = 4, d_{hg} = 512, V = 1024$)
model for one hour on Apple M3 Ultra `metal-f32` under two data budgets — `45.2`
passes over the `22.5 MB` TinyStories `valid` slice versus `2.41` passes over a
`400 MB` `train` slice (one run each, `seed = 0`) — compares multi-epoch
repetition against fresh stories and checks two generated replies against an
unseen split (`bigbabytalk.provenance.trace_text_provenance`).

```math
s \;=\; f_1 \;\mid\; f_2 \;\mid\; \dots \;\mid\; f_m,
\qquad
f_r \;=\; \arg\max_{u \preceq s[i_r:]}\ \big\{\lvert u \rvert \;:\; u \text{ occurs verbatim in } T\big\}
```

```sh
python3 experiments/train_and_chat.py --minutes 60
python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60
python3 experiments/trace_provenance.py
```

<img src="epochs.png" width="880" alt="1-hour M3 Ultra training curves comparing 45.2 passes on 22.5 MB against 2.41 passes on 400 MB TinyStories">

## 1. `2.41` passes on `400 MB` vs. `45.2` passes on `22.5 MB` (single runs)

Both single-seed runs follow nearly the same trajectory for the first `14`
minutes (`~10x` passes on `22.5 MB` vs. `~0.6x` passes on `400 MB`). Past `~10`
passes, the `22.5 MB` run flattens at pre-cooldown `val = 0.479 nats/char`
(`0.691 bpc`), whereas `2.41` passes of fresh stories reach `val = 0.424 nats/char`
(`0.611 bpc`).

*(Note: both checkpoints come from an earlier harness revision that ran a final
12-minute synthetic prompt cooldown, raising terminal prose `val` to `0.551`
`[0.539, 0.563]` (`1,027`w) / `test = 0.557` `[0.545, 0.569]` (`1,068`w) on the
`22.5 MB` run and `val = 0.492` `[0.483, 0.502]` (`1,015`w) / `test = 0.507`
`[0.497, 0.516]` (`1,054`w) on the `400 MB` run under full-split `float64`
moving-block 95% bootstrap intervals; `train_and_chat.py` has since removed
synthetic prompt wrapping on plain prose corpora.)*

---

## 2. Phase 2 control: `400` untouched held-out stories vs. `50` blind prompts (`prompts/blind_50.txt`)

Pre-registered in [`docs/PREDICTIONS.md`](../../docs/PREDICTIONS.md) (`e7c48b6`)
before execution and reproduced by
[`experiments/eval_epochs_control.py`](../../experiments/eval_epochs_control.py)
(cross-checked bit-for-bit against `bigbabytalk.provenance.trace_text_provenance`),
this control evaluates **both** checkpoints on all `50` frozen prompts in
[`prompts/blind_50.txt`](../../prompts/blind_50.txt) (`max_new_tokens = 120`,
scoring strictly the generated continuation after stripping the prompt) under
**greedy decoding** (`T = 0.0`, `n = 50`) and **sampled decoding** (`T = 0.72,
top_p = 0.90, rep = 1.12`, `3 seeds × 50 prompts = 150` continuations), side by
side with the **`400` untouched held-out `test` stories themselves** (both full
stories and `~290`-character slices skipping the prompt-length opening offset so
passage length and story position match the generated continuations):

```sh
python3 experiments/eval_epochs_control.py --out artifacts/epochs_control_receipt.json
python3 experiments/plot_results_gallery.py
```

<img src="blind50_control.png" width="880" alt="Phase 2 verbatim-span control comparing 400 untouched held-out TinyStories stories against all 50 blind_50.txt continuations (greedy and 3-seed sampled)">

### A. Against `392.0M`-character `train400` split (`train400_2x` = seen `2.41x`; `valid_45x` = unseen `0.00x`)

| Passage set (scored against `392.0M` `train400` chars) | $n$ | Mean chars | Max LCS (`mean ± std`, med `[IQR]`) | `3-seed` mean ± std | Passages `>= 48c` | Chars in `>= 48c` (`mean ± std`) | Novel 16-grams | Novel 32-grams |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |
| `400` untouched held-out stories *(full stories, unseen)* | `400` | `796 ± 331` | `73.7 ± 23.1` (`70 [59, 85]`, max `239`) | deterministic | `92.8%` | `27.6 ± 17.2%` | `17.0 ± 9.0%` | `71.8 ± 13.7%` |
| `400` untouched held-out stories *(length-matched slices, unseen)* | `400` | `297 ± 120` | `53.5 ± 16.3` (`52 [43, 62]`, max `158`) | deterministic | `60.5%` | `20.9 ± 22.3%` | `16.5 ± 11.6%` | `71.2 ± 22.5%` |
| `train400` (`2.41x`, **seen**) · `blind_50` sampled (`3 × 50`) | `150` | `291 ± 125` | `48.8 ± 15.1` (`47 [40, 57]`, max `103`) | `48.8 ± 1.4` (`48.0 ± 4.3%` $\ge 48\text{c}$) | `48.0%` | `14.7 ± 19.3%` | `18.0 ± 13.9%` | `76.9 ± 17.9%` |
| `valid` (`45.2x`, **unseen** on `train400`) · `blind_50` sampled (`3 × 50`) | `150` | `278 ± 129` | `49.6 ± 15.3` (`48 [41, 58]`, max `104`) | `49.6 ± 0.6` (`50.0 ± 1.6%` $\ge 48\text{c}$) | `50.0%` | `14.5 ± 18.9%` | `20.7 ± 15.3%` | `77.5 ± 18.6%` |
| `train400` (`2.41x`, **seen**) · `blind_50` greedy (`T = 0`) | `50` | `276 ± 118` | `52.4 ± 15.3` (`52 [46, 62]`, max `86`) | deterministic | `70.0%` | `29.7 ± 26.6%` | `12.2 ± 12.3%` | `62.1 ± 23.1%` |
| `valid` (`45.2x`, **unseen** on `train400`) · `blind_50` greedy (`T = 0`) | `50` | `295 ± 111` | `55.3 ± 18.0` (`55 [44, 70]`, max `99`) | deterministic | `62.0%` | `28.6 ± 29.3%` | `15.5 ± 16.4%` | `66.7 ± 23.3%` |

### B. Against `21.5M`-character `valid` split (`valid_45x` = seen `45.2x`; `train400_2x` = unseen `0.00x`)

| Passage set (scored against `21.5M` `valid` chars) | $n$ | Mean chars | Max LCS (`mean ± std`, med `[IQR]`) | `3-seed` mean ± std | Passages `>= 48c` | Chars in `>= 48c` (`mean ± std`) | Novel 16-grams | Novel 32-grams |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |
| `400` untouched held-out stories *(full stories, unseen)* | `400` | `808 ± 334` | `59.5 ± 17.5` (`57 [47, 69]`, max `154`) | deterministic | `74.8%` | `11.6 ± 10.2%` | `40.5 ± 12.3%` | `87.9 ± 7.9%` |
| `400` untouched held-out stories *(length-matched slices, unseen)* | `400` | `281 ± 128` | `41.9 ± 13.3` (`40 [33, 49]`, max `114`) | deterministic | `27.8%` | `6.5 ± 12.7%` | `40.5 ± 17.2%` | `88.9 ± 15.1%` |
| `valid` (`45.2x`, **seen**) · `blind_50` sampled (`3 × 50`) | `150` | `278 ± 129` | `43.1 ± 13.5` (`42 [34, 50]`, max `92`) | `43.1 ± 0.1` (`33.3 ± 2.5%` $\ge 48\text{c}$) | `33.3%` | `7.3 ± 12.0%` | `39.1 ± 16.8%` | `88.9 ± 11.8%` |
| `train400` (`2.41x`, **unseen** on `valid`) · `blind_50` sampled (`3 × 50`) | `150` | `291 ± 125` | `41.1 ± 12.0` (`40 [34, 47]`, max `74`) | `41.1 ± 1.0` (`24.7 ± 7.4%` $\ge 48\text{c}$) | `24.7%` | `5.5 ± 11.3%` | `38.0 ± 16.2%` | `89.3 ± 14.0%` |
| `valid` (`45.2x`, **seen**) · `blind_50` greedy (`T = 0`) | `50` | `295 ± 111` | `49.0 ± 16.3` (`46 [39, 56]`, max `98`) | deterministic | `48.0%` | `17.3 ± 23.1%` | `32.5 ± 20.3%` | `81.2 ± 17.4%` |
| `train400` (`2.41x`, **unseen** on `valid`) · `blind_50` greedy (`T = 0`) | `50` | `276 ± 118` | `45.6 ± 13.5` (`45 [40, 51]`, max `86`) | deterministic | `46.0%` | `11.8 ± 15.9%` | `28.9 ± 18.7%` | `78.8 ± 20.4%` |

What the 400-story and 50-prompt distributions show:

1. **Untouched held-out TinyStories stories routinely exceed `48` verbatim characters.**
   Against `392.0M` training characters, **`92.8%` of full untouched held-out
   stories** (`LCS = 73.7 ± 23.1c`, max `239c`) and **`60.5%` of length-matched
   `~297`-character held-out slices** (`LCS = 53.5 ± 16.3c`) contain a `>= 48`-character
   verbatim substring because GPT-3.5/4 TinyStories reuses stock clauses across
   millions of stories. Against the `18.3x` smaller `21.5M`-character `valid`
   split, length-matched held-out stories drop to `41.9 ± 13.3c` (`27.8% >= 48c`).
   Consequently, a raw `< 48`-character single-sample check (`docs/PLAN.md` Risk #1)
   is sensitive to reference-corpus size and dataset boilerplate; verbatim overlap
   must be judged relative to length-matched held-out text on the same reference
   split.
2. **At `2.41` passes (`400 MB`), sampled `blind_50` continuations show no excess
   verbatim overlap over untouched held-out stories or an unseen checkpoint.**
   Against `392.0M` `train400` characters, `train400` (`2.41x`, seen) sampled
   continuations score `LCS = 48.8 ± 15.1c` (`48.0% >= 48c`, `76.9%` novel
   32-grams), which is slightly lower overlap than length-matched untouched
   held-out stories (`53.5 ± 16.3c`, `60.5% >= 48c`, `71.2%` novel 32-grams) and
   within `0.8` chars of `valid_45x` (`49.6 ± 15.3c`), which never trained on
   `train400`.
3. **Greedy decoding (`T = 0`) and `45.2` passes increase high-frequency span reuse.**
   Greedy argmax decoding raises characters inside `>= 48c` spans from `14.7%`
   (sampled) to `29.7%` on `train400`, and on `21.5M` `valid` the `45.2x`-pass
   checkpoint exhibits a modest seen-vs-unseen uplift (`43.1 ± 0.1c` vs.
   `41.1 ± 1.0c` sampled across 3 seeds; `17.3%` vs. `11.8%` chars in `>= 48c`
   spans under greedy decoding).

---

## 3. Illustrative unseen-split LZ77 decomposition on two REPL replies (`400 MB`, `2.41x` passes)

Scoring two interactive REPL replies with `bigbabytalk.provenance.trace_text_provenance`
against both the **seen `392.0M`-character `train` split** and the **disjoint,
unseen `21.5M`-character `valid` split** (`0.00x` passes) illustrates individual
stock phrases shared across splits:

<img src="train400_provenance.png" width="880" alt="400 MB train slice (2.41 passes) REPL session shaded by verbatim training-data span length">

| Turn | Prompt | Against seen `392.0M` `train` (`2.41x` passes) | Against **unseen** `21.5M` `valid` (`0.00x` passes) |
| ---: | --- | --- | --- |
| 1 | `Hi I'm James.` (`677` chars, `23` factors) | Max LCS = `68c`, `>= 48c` = 33%, novel 32-grams = 56.2% | Max LCS = `68c` *(same substring)*, `>= 48c` = 24%, novel 32-grams = 73.8% |
| 2 | `Are you alright little one?` (`469` chars, `18` factors) | Max LCS = `70c`, `>= 48c` = 16%, novel 32-grams = 76.9% | Max LCS = `63c` *(same clause)*, `>= 48c` = 16%, novel 32-grams = 85.8% |

The `68`-character match (`"Once upon a time, there was an adorable little boy named Tim. He loved"`)
and `63`-character match (`"sun. But then, something unexpected happened! A big wind came "`)
also occur verbatim in the unseen `valid` split, consistent with the 400-story
held-out baseline in Section 2.

**Turn 1 (`400 MB`, `step 48,899`) — `Hi I'm James.`**

**<ins>Once upon a time, there was an adorable little boy named Tim. </ins>**<sub>62c·2×</sub> **∣** **<ins>He loved to play with his toy cars and trucks in the </ins>**<sub>53c·1×</sub> **∣** <ins>park. One day, he found a big red ball </ins><sub>39c·1×</sub> **∣** <ins>in his yard. Tim thought it would be fun to </ins><sub>44c·7×</sub> **∣** <ins>use the red ball to </ins><sub>20c·1×</sub> **∣** <ins>play with. Tim started to p</ins><sub>27c·4×</sub> **∣** <ins>ush the ball around and </ins><sub>24c·1×</sub> **∣** <ins>catch it. Suddenly, the ball went into </ins><sub>39c·1×</sub> **∣** the hole! It <sub>13c·8×</sub> **∣** hit a tall tree <sub>16c·1×</sub> **∣** <ins>and broke a window. The window </ins><sub>31c·1×</sub> **∣** <ins>fell down and it broke</ins><sub>22c·1×</sub> **∣** <ins> into many pieces. Tim was very sad. He </ins><sub>40c·6×</sub> **∣** <ins>tried to fix the broken </ins><sub>24c·46×</sub> **∣** <ins>window, but it did not </ins><sub>23c·2×</sub> **∣** work. His mom sa<sub>16c·7×</sub> **∣** <ins>w him and came over. She saw the </ins><sub>33c·2×</sub> **∣** <ins>broken window and said, "</ins><sub>25c·3×</sub> **∣** Tim, you need to fi<sub>19c·5×</sub> **∣** x your hand.<sub>12c·1×</sub> **∣** <ins> You must be more careful next time</ins><sub>35c·2×</sub> **∣** <ins>." Tim nodded and promised to be more careful</ins><sub>45c·3×</sub> **∣**  with his toys.<sub>15c·3272×</sub>

**Turn 2 (`400 MB`, `step 48,899`) — `Are you alright little one?`**

Here he <sub>8c·8×</sub> **∣** <ins>woke up in the morning. T</ins><sub>25c·1×</sub> **∣** <ins>he sky was blue and it was a </ins><sub>29c·1×</sub> **∣** happy day for the <sub>18c·26×</sub> **∣** **<ins>sun. But then, something unexpected happened! A big wind came and </ins>**<sub>66c·1×</sub> **∣** <ins>took her back to the ground. </ins><sub>29c·2×</sub> **∣** <ins>She ran back to her house and st</ins><sub>32c·1×</sub> **∣** arted to climb. In<sub>18c·3×</sub> **∣** <ins>side, she found many pretty things</ins><sub>34c·1×</sub> **∣** <ins>. The sun shined on the w</ins><sub>25c·2×</sub> **∣** alls, and soon <sub>15c·1×</sub> **∣** <ins>the door was full of </ins><sub>21c·1×</sub> **∣** <ins>bright colors. The sun s</ins><sub>24c·1×</sub> **∣** <ins>miled and said, "Thank you, wind!" </ins><sub>35c·2×</sub> **∣** Now, the sun had <sub>17c·2×</sub> **∣** <ins>two friends who loved t</ins><sub>23c·41×</sub> **∣** <ins>he sky. They played together every day</ins><sub>38c·1×</sub> **∣**  in the sky.<sub>12c·19457×</sub>

---

## 4. Six-turn REPL session after `45.2x` passes (`22.5 MB` `valid`)

<img src="valid_provenance.png" width="880" alt="22.5 MB valid split (45.2 passes) unedited REPL session shaded by verbatim training-data span length">

At step `50,049` (`weights_sha256 = d01487275333171e33ea0a1d3209d463269fc3bd843551feb6d604319dc5b810`),
decomposing the 6 REPL turns against the `21,485,036` training characters gives:

| Turn | Prompt | Reply chars | Greedy LZ factors | Max verbatim LCS (chars) | Chars in `>= 48c` spans | Novel 16-grams | Novel 32-grams |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Hi` | 623 | 28 | `81` | 17% (`107 / 623`) | 20.7% | 73.8% |
| 2 | `Who are you?` | 451 | 26 | `32` | 0% (`0 / 451`) | 28.7% | 99.8% |
| 3 | `My name is James` | 288 | 20 | `44` | 0% (`0 / 288`) | 58.2% | 93.4% |
| 4 | `Can you tell me what's going on here?` | 39 | 3 | `23` | 0% (`0 / 39`) | 50.0% | 100.0% |
| 5 | `You're very funny.` | 243 | 15 | `34` | 0% (`0 / 243`) | 44.7% | 98.1% |
| 6 | `This has been real` | 771 | 40 | `46` | 0% (`0 / 771`) | 31.5% | 90.3% |

## The checks

- **Two-pointer verbatim witness scan (`bigbabytalk.provenance.exact_max_matches`,
  `trace_text_provenance`):** computes maximal verbatim prefixes at every
  character offset $i$; each **`∣`** marks an offset where no training story
  continues the preceding factor.
- **Unseen-split comparison:** scoring against a disjoint `0.00x`-pass shard
  separates stock corpus phrases from training-split-specific strings on the
  sampled turns.

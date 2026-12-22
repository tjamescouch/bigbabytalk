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

## 2. Unseen-split LZ77 evidence from two replies (`400 MB`, `2.41x` passes)

Generated TinyStories passages from the `400 MB` run contain `50–70`-character
substrings that match `train.u16.bin`. Scoring the two REPL replies below with
`bigbabytalk.provenance.trace_text_provenance` against both the **seen
`392.0M`-character `train` split** and the **disjoint, unseen `21.5M`-character
`valid` split** (`0.00x` passes) provides evidence from two replies that these
long spans are stock GPT-4 TinyStories templates rather than memorized training
stories:

<img src="train400_provenance.png" width="880" alt="400 MB train slice (2.41 passes) REPL session shaded by verbatim training-data span length">

| Turn | Prompt | Against seen `392.0M` `train` (`2.41x` passes) | Against **unseen** `21.5M` `valid` (`0.00x` passes) |
| ---: | --- | --- | --- |
| 1 | `Hi I'm James.` (`677` chars, `23` factors) | Max LCS = `68c`, `>= 48c` = 33%, novel 32-grams = 56.2% | Max LCS = `68c` *(same substring)*, `>= 48c` = 24%, novel 32-grams = 73.8% |
| 2 | `Are you alright little one?` (`469` chars, `18` factors) | Max LCS = `70c`, `>= 48c` = 16%, novel 32-grams = 76.9% | Max LCS = `63c` *(same clause)*, `>= 48c` = 16%, novel 32-grams = 85.8% |

The `68`-character match (`"Once upon a time, there was an adorable little boy named Tim. He loved"`)
and `63`-character match (`"sun. But then, something unexpected happened! A big wind came "`)
also occur verbatim in the unseen `valid` split. *(Scope limitation: two
interactive replies are illustrative evidence, not a distributional baseline;
measuring the same LZ77 span statistics across `400` real held-out stories and
all `50` fixed prompts in `prompts/blind_50.txt` is scheduled for Phase 2.)*

**Turn 1 (`400 MB`, `step 48,899`) — `Hi I'm James.`**

**<ins>Once upon a time, there was an adorable little boy named Tim. </ins>**<sub>62c·2×</sub> **∣** **<ins>He loved to play with his toy cars and trucks in the </ins>**<sub>53c·1×</sub> **∣** <ins>park. One day, he found a big red ball </ins><sub>39c·1×</sub> **∣** <ins>in his yard. Tim thought it would be fun to </ins><sub>44c·7×</sub> **∣** <ins>use the red ball to </ins><sub>20c·1×</sub> **∣** <ins>play with. Tim started to p</ins><sub>27c·4×</sub> **∣** <ins>ush the ball around and </ins><sub>24c·1×</sub> **∣** <ins>catch it. Suddenly, the ball went into </ins><sub>39c·1×</sub> **∣** the hole! It <sub>13c·8×</sub> **∣** hit a tall tree <sub>16c·1×</sub> **∣** <ins>and broke a window. The window </ins><sub>31c·1×</sub> **∣** <ins>fell down and it broke</ins><sub>22c·1×</sub> **∣** <ins> into many pieces. Tim was very sad. He </ins><sub>40c·6×</sub> **∣** <ins>tried to fix the broken </ins><sub>24c·46×</sub> **∣** <ins>window, but it did not </ins><sub>23c·2×</sub> **∣** work. His mom sa<sub>16c·7×</sub> **∣** <ins>w him and came over. She saw the </ins><sub>33c·2×</sub> **∣** <ins>broken window and said, "</ins><sub>25c·3×</sub> **∣** Tim, you need to fi<sub>19c·5×</sub> **∣** x your hand.<sub>12c·1×</sub> **∣** <ins> You must be more careful next time</ins><sub>35c·2×</sub> **∣** <ins>." Tim nodded and promised to be more careful</ins><sub>45c·3×</sub> **∣**  with his toys.<sub>15c·3272×</sub>

**Turn 2 (`400 MB`, `step 48,899`) — `Are you alright little one?`**

Here he <sub>8c·8×</sub> **∣** <ins>woke up in the morning. T</ins><sub>25c·1×</sub> **∣** <ins>he sky was blue and it was a </ins><sub>29c·1×</sub> **∣** happy day for the <sub>18c·26×</sub> **∣** **<ins>sun. But then, something unexpected happened! A big wind came and </ins>**<sub>66c·1×</sub> **∣** <ins>took her back to the ground. </ins><sub>29c·2×</sub> **∣** <ins>She ran back to her house and st</ins><sub>32c·1×</sub> **∣** arted to climb. In<sub>18c·3×</sub> **∣** <ins>side, she found many pretty things</ins><sub>34c·1×</sub> **∣** <ins>. The sun shined on the w</ins><sub>25c·2×</sub> **∣** alls, and soon <sub>15c·1×</sub> **∣** <ins>the door was full of </ins><sub>21c·1×</sub> **∣** <ins>bright colors. The sun s</ins><sub>24c·1×</sub> **∣** <ins>miled and said, "Thank you, wind!" </ins><sub>35c·2×</sub> **∣** Now, the sun had <sub>17c·2×</sub> **∣** <ins>two friends who loved t</ins><sub>23c·41×</sub> **∣** <ins>he sky. They played together every day</ins><sub>38c·1×</sub> **∣**  in the sky.<sub>12c·19457×</sub>

---

## 3. Six-turn REPL session after `45.2x` passes (`22.5 MB` `valid`)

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

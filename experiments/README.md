# `experiments/` — Metal Sweeps, 1-Hour Chat Training, and Verbatim Provenance

Scripts in this folder run the empirical studies summarized in the root
[`README.md`](../README.md) and [`docs/PROTOTYPING.md`](../docs/PROTOTYPING.md):

| Script | Purpose |
| --- | --- |
| [`sweep_sel2metal.py`](sweep_sel2metal.py) | Round 1 & Round 2 unchunked `sel2metal` Apple Silicon GPU convergence sweeps (`--suite quick` / `all`, `--model bpe` / `char`, `--seeds 0,1,2`, `--verify-numpy`) |
| [`plot_prototyping.py`](plot_prototyping.py) | Re-renders [`figures/sel_prototyping_preliminary.png`](../figures/sel_prototyping_preliminary.png) from `artifacts/sweeps/` receipts (with verified 3-seed fallbacks) |
| [`train_and_chat.py`](train_and_chat.py) | Wall-clock 2-phase WSD-3 pretrain + Story-Chat SFT cooldown trainer and KV-cached streaming chat REPL for `r2_08` (`ALiBi + RMSNorm + SwiGLU`) |
| [`fetch_tinystories.py`](fetch_tinystories.py) | Pre-downloads and constant-RAM-shards a `400 MB` HTTP `Range` slice (`--max-mb 400`) or the full `2.23 GB` `TinyStoriesV2-GPT4-train.txt` corpus (`--full`) |
| [`trace_provenance.py`](trace_provenance.py) | Computes exact greedy LZ77 verbatim factors & per-character max training-set spans on generated text, and renders `figures/chat_r2_08_curve.png` + `figures/chat_r2_08_provenance.png` |

## 1. `sweep_sel2metal.py`: 4-second `tiny` GPU ablations

Runs 850-step training curves directly inside `sel2metal` (`metal-f32` or
`metal-df64`) and checks every resulting checkpoint in an independent `float64`
NumPy forward pass across all held-out windows (`325` BPE windows, `797`
character windows):

```sh
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy
python3 experiments/sweep_sel2metal.py --suite all --seeds 0,1,2 --verify-numpy
python3 experiments/sweep_sel2metal.py --model char --only r2_01,r2_03,r2_06,r2_08 --seeds 0,1,2 --verify-numpy
python3 experiments/plot_prototyping.py
```

Full per-seed tables, schedule-vs-architecture decomposition, and methodological
caveats (`val`/`test` separation and per-variant LR sensitivity) live in
[`docs/PROTOTYPING.md`](../docs/PROTOTYPING.md).

## 2. `train_and_chat.py` & `fetch_tinystories.py`: corpus tiers and pass counts

By default, `train_and_chat.py` uses the `22.5 MB` `TinyStoriesV2-GPT4-valid.txt`
file (`26,900` train / `400` val / `400` test stories after dropping `babytalk`
overlaps) so a first run starts in ~5 seconds. On an Apple M3 Ultra (`medium`
preset: `2,167,552` weights, `L = 192`, `batch = 32`), 60 minutes executes
`~50,000` steps (`~971M` characters = **`45.2` passes** over `21.5M` training
characters).

To keep pass count under `docs/PLAN.md`'s 4-epoch ceiling—or strictly single-pass
(`< 0.5x`)—use `--corpus train` with `--max-mb` or `--corpus full`:

| Command | Raw corpus | Source & license (downloaded to `~/.cache/sel`, never in git) | Default checkpoint dir |
| --- | ---: | --- | --- |
| `python3 experiments/train_and_chat.py --minutes 60` | `22.5 MB` | `TinyStoriesV2-GPT4-valid` (`CDLA-Sharing-1.0`, ~45x passes/hr) | `checkpoints/chat_r2_08` |
| `python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60` | `400 MB` | `TinyStoriesV2-GPT4-train` slice (`CDLA-Sharing-1.0`, ~2.4x passes/hr) | `checkpoints/chat_r2_08_train` |
| `python3 experiments/train_and_chat.py --corpus full --minutes 60` | `2.23 GB` | `TinyStoriesV2-GPT4-train` full (`CDLA-Sharing-1.0`, `< 0.5x` pass/hr) | `checkpoints/chat_r2_08_train` |
| `python3 experiments/train_and_chat.py --corpus oasst2 --minutes 60` | `54.4 MB` `.gz` | **100% human-authored** `OpenAssistant/oasst2` multi-turn Q&A/reasoning (**`Apache-2.0`**, zero LLM distillation) | `checkpoints/chat_r2_08_oasst2` |
| `python3 experiments/train_and_chat.py --corpus simplewiki --minutes 60` | `~430 MB` `.bz2`/`.gz` | **100% human-authored** Simple English Wikipedia (`CC-BY-SA-4.0`) + `oasst2` (`Apache-2.0`) + `databricks-dolly-15k` (`CC-BY-SA-3.0`) | `checkpoints/chat_r2_08_simplewiki` |

*License audit note:* `allenai/soda` (distilled from OpenAI `text-davinci-002`/`003`, subject to OpenAI API Terms of Use) and `HuggingFaceTB/smoltalk` / `smol-smoltalk` (generated from `Llama-3.1-405B-Instruct` under Meta's Llama 3.1 Community License derivative-naming rules plus `OpenHermes-2.5` GPT-4 outputs) are intentionally excluded. No third-party datasets or tokenized shards are stored or redistributed in this repository; downloads go directly to the user's local `~/.cache/sel/` and gitignored `artifacts/`.

Corpora larger than `64 MB` use a two-pass constant-RAM streaming tokenizer and
rotate `8M`-token (`~25 MB`) `memmap` slices across `sel2metal` chunks so the
trainer sweeps linearly across hundreds of millions of tokens without cycling.

Inside the REPL (`You >`), slash commands control decoding and live provenance
inspection:

- `/trace` (or `/trace <custom text>`): decomposes Baby's last reply into exact greedy verbatim factors against `train.u16.bin`
- `/raw <prompt>`: switches out of `User:` / `Baby:` framing for raw story continuation
- `/temp <T>`, `/top_p <P>`, `/rep <R>`, `/tokens <N>`, `/reset`, `/quit`

## 3. Verbatim training-data provenance on the 1-hour `valid`-split session

At step `50,049` (`weights_sha256 = d01487275333171e33ea0a1d3209d463269fc3bd843551feb6d604319dc5b810`,
`val = 0.5549`, `chat_val = 0.4784`, untouched `test = 0.5538 nats/char`), the
unedited first 6-turn REPL session decomposes against all `21,485,036`
whitespace-normalized training characters as follows:

| Turn | Prompt (`You >`) | Reply chars | Greedy LZ factors | Max verbatim LCS (chars) | Chars in `>= 48c` spans | Novel 16-grams | Novel 32-grams |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Hi` | 623 | 28 | **81** | 17% (`107 / 623`) | 20.7% | 73.8% |
| 2 | `Who are you?` | 451 | 26 | **32** | 0% (`0 / 451`) | 28.7% | 99.8% |
| 3 | `My name is James` | 288 | 20 | **44** | 0% (`0 / 288`) | 58.2% | 93.4% |
| 4 | `Can you tell me what's going on here?` | 39 | 3 | **23** | 0% (`0 / 39`) | 50.0% | 100.0% |
| 5 | `You're very funny.` | 243 | 15 | **34** | 0% (`0 / 243`) | 44.7% | 98.1% |
| 6 | `This has been real` | 771 | 40 | **46** | 0% (`0 / 771`) | 31.5% | 90.3% |

### Full greedy verbatim splice breakdown (Turns 1–6)

Every **`∣`** below marks an exact character offset where **zero** stories in
the `21,485,036`-character training split continue the preceding substring
(`<ins>...</ins>` = verbatim span of `20–47` chars; `**<ins>...</ins>**` =
verbatim span of `>= 48` chars; subscript `len·N×` = character length and exact
count in `train.u16.bin`):

**Turn 1 — `You > Hi`**

**<ins>Once upon a time, there was a little boy named Tim. He loved to play outside and </ins>**<sub>81c·2×</sub> **∣** <ins>find new things. One day, </ins><sub>26c·8×</sub> **∣** <ins>he found a big hole in the ground. Tim </ins><sub>39c·1×</sub> **∣** <ins>was curious about what was inside the </ins><sub>38c·5×</sub> **∣** hole. He w<sub>10c·9×</sub> **∣** <ins>ent into the hole and </ins><sub>22c·1×</sub> **∣** <ins>saw a small bug. The bug was </ins><sub>29c·7×</sub> **∣** very patient. T<sub>15c·2×</sub> **∣** <ins>im wanted to see if </ins><sub>20c·1×</sub> **∣** the bug could <sub>14c·6×</sub> **∣** open any door<sub>13c·4×</sub> **∣**  he could do. <sub>14c·10×</sub> **∣** So, he asked the b<sub>18c·1×</sub> **∣** ug, "Wh<sub>7c·4×</sub> **∣** at are you?" The <sub>17c·7×</sub> **∣** bug said, "I am <sub>16c·7×</sub> **∣** <ins>going on a trip with </ins><sub>21c·9×</sub> **∣** <ins>my family." Tim smiled and </ins><sub>27c·1×</sub> **∣** <ins>said, "You are a good friend." </ins><sub>31c·1×</sub> **∣** <ins>They walked down the h</ins><sub>22c·1×</sub> **∣** <ins>ill together. When they reached the </ins><sub>36c·2×</sub> **∣** hole, the <sub>10c·4×</sub> **∣** bug found <sub>10c·9×</sub> **∣** out it was not a <sub>17c·2×</sub> **∣** big hole an<sub>11c·19×</sub> **∣** <ins>ymore. Tim was happy and played </ins><sub>32c·1×</sub> **∣** <ins>near the hole all day</ins><sub>21c·1×</sub> **∣**  long.<sub>6c·1508×</sub>

**Turn 2 — `You > Who are you?`**

Hey <sub>4c·47×</sub> **∣** is a very <sub>10c·54×</sub> **∣** honest boy. He like<sub>19c·1×</sub> **∣** <ins>s to play with his friends</ins><sub>26c·2×</sub> **∣** <ins> and read books together. </ins><sub>26c·1×</sub> **∣** <ins>One day, he found an old </ins><sub>25c·5×</sub> **∣** power in <sub>9c·1×</sub> **∣** <ins>the attic. It was a </ins><sub>20c·2×</sub> **∣** small motor <sub>12c·2×</sub> **∣** that could sing <sub>16c·2×</sub> **∣** for their team. The<sub>19c·2×</sub> **∣**  motor was <sub>11c·1×</sub> **∣** <ins>soft and smelled nice. </ins><sub>23c·1×</sub> **∣** <ins>Tim wanted to taste </ins><sub>20c·3×</sub> **∣** <ins>it. So, he asked his friend</ins><sub>27c·1×</sub> **∣** s to show them the <sub>19c·1×</sub> **∣** <ins>pretty picture. They </ins><sub>21c·1×</sub> **∣** all looked at the p<sub>19c·3×</sub> **∣** icture and l<sub>12c·3×</sub> **∣** aughed. After they <sub>19c·2×</sub> **∣** finished, Tim felt <sub>19c·1×</sub> **∣** <ins>very hungry. He went </ins><sub>21c·6×</sub> **∣** back to bed <sub>12c·1×</sub> **∣** and dream of h<sub>14c·1×</sub> **∣** is fun day with h<sub>17c·1×</sub> **∣** is new toy.<sub>11c·50×</sub>

**Turn 3 — `You > My name is James`**

Caterpillar<sub>11c·11×</sub> **∣** s," Mommy said, <sub>16c·2×</sub> **∣** pointing to the en<sub>18c·1×</sub> **∣** trance. <sub>8c·6×</sub> **∣** "What's inside?" <sub>17c·2×</sub> **∣** James a<sub>7c·10×</sub> **∣** sked, looking at <sub>17c·6×</sub> **∣** each other. "That<sub>17c·4×</sub> **∣** 's a pe<sub>7c·2×</sub> **∣** rfect toy!<sub>10c·1×</sub> **∣** " he shouted. "<sub>15c·10×</sub> **∣** I'm a r<sub>7c·1×</sub> **∣** egular toy<sub>10c·1×</sub> **∣** ," said Lily. "<sub>15c·21×</sub> **∣** <ins>Let's go home and play with </ins><sub>28c·2×</sub> **∣** it." The two <sub>13c·2×</sub> **∣** of them l<sub>9c·12×</sub> **∣** eft their <sub>10c·16×</sub> **∣** owners and <sub>11c·1×</sub> **∣** <ins>went home with a big smile on their faces.</ins><sub>42c·3×</sub>

**Turn 4 — `You > Can you tell me what's going on here?`**

<ins>That was the best part</ins><sub>22c·1×</sub> **∣**  of him! <sub>9c·1×</sub> **∣** The end.<sub>8c·554×</sub>

**Turn 5 — `You > You're very funny.`**

Now, I w<sub>8c·16×</sub> **∣** onder how it <sub>13c·2×</sub> **∣** would rise and <sub>15c·3×</sub> **∣** make friends." T<sub>16c·4×</sub> **∣** <ins>om was so happy that he could </ins><sub>30c·4×</sub> **∣** understand why <sub>15c·101×</sub> **∣** <ins>everyone was looking at h</ins><sub>25c·2×</sub> **∣** is regular <sub>11c·10×</sub> **∣** parts of h<sub>10c·1×</sub> **∣** is life. A<sub>10c·1×</sub> **∣** <ins>nd every time he looked a</ins><sub>25c·1×</sub> **∣** round, he <sub>10c·27×</sub> **∣** <ins>knew that he could always find a </ins><sub>33c·1×</sub> **∣** way to get the<sub>14c·26×</sub> **∣** m there.<sub>8c·22×</sub>

**Turn 6 — `You > This has been real`**

<ins>Every day he would go on </ins><sub>25c·1×</sub> **∣** his secret world<sub>16c·1×</sub> **∣** . One morning he w<sub>18c·3×</sub> **∣** <ins>ent to the park with his mom and his </ins><sub>37c·5×</sub> **∣** <ins>mom. She was very proud of him for </ins><sub>35c·1×</sub> **∣** being a good boy. <sub>18c·4×</sub> **∣** <ins>When they arrived at the park, </ins><sub>31c·5×</sub> **∣** <ins>Tom saw a big slide. He wanted to </ins><sub>34c·1×</sub> **∣** try it but <sub>11c·1×</sub> **∣** <ins>his mom said, "No, Tom</ins><sub>22c·2×</sub> **∣** ! Don't touch th<sub>16c·5×</sub> **∣** at slide!" <sub>11c·1×</sub> **∣** <ins>But Tom did not listen. He wa</ins><sub>29c·2×</sub> **∣** nted to climb the s<sub>19c·1×</sub> **∣** lide. So<sub>8c·4×</sub> **∣**  he ran to the s<sub>16c·5×</sub> **∣** lide and tried to <sub>18c·2×</sub> **∣** stretch again. Th<sub>17c·1×</sub> **∣** <ins>is time, he did not </ins><sub>20c·2×</sub> **∣** see a man w<sub>11c·14×</sub> **∣** <ins>ho was very intelligent. </ins><sub>25c·1×</sub> **∣** The man saw <sub>12c·25×</sub> **∣** what Tom was <sub>13c·1×</sub> **∣** doing and came <sub>15c·3×</sub> **∣** <ins>over. He looked at the </ins><sub>23c·2×</sub> **∣** boy's hand and the<sub>18c·1×</sub> **∣**  girl laughed. <sub>15c·6×</sub> **∣** <ins>He thought it was funny. He s</ins><sub>29c·1×</sub> **∣** <ins>aid, "I told you to be careful</ins><sub>30c·6×</sub> **∣**  when I can<sub>11c·2×</sub> **∣**  get the s<sub>10c·69×</sub> **∣** lide!" But <sub>11c·3×</sub> **∣** <ins>the boy didn't listen. </ins><sub>23c·2×</sub> **∣** Instead, s<sub>10c·26×</sub> **∣** <ins>omething unexpected happened! A big dog </ins><sub>40c·1×</sub> **∣** jumped out of the s<sub>19c·4×</sub> **∣** lide and took t<sub>15c·2×</sub> **∣** he slide b<sub>10c·9×</sub> **∣** ack to Tom. The b<sub>17c·1×</sub> **∣** oy caught the<sub>13c·3×</sub>

## 4. Verbatim provenance & unseen-split control on the `400 MB` (`2.41x` passes) session

Running the exact same `2,167,552`-weight `r2_08` architecture for 60 minutes on
`--corpus train --max-mb 400` (`487,320` train stories, `392,649,391` train
chars, `124,510,947` BPE tokens, step `48,899`,
`weights_sha256 = 7d91cba06e3c15ee81593f5eeb2d1862187b8b7b90f5906033ead11a59b1ecb4`)
lowers pre-SFT story `val` from `0.4793` to **`0.4235 nats/char` (`0.611 bpc`)**,
post-SFT `chat_val` from `0.4784` to **`0.3494 nats/char`**, and untouched
`float64` `test` from `0.5538` to **`0.5153 nats/char` (`0.7435 bpc`)** at only
**`2.41` passes** over the training split (`~1.8` passes during raw pretraining).

Scoring its two REPL replies against **both** its own `392.0M`-character
training split **and** the disjoint, completely unseen `21.5M`-character
`valid` split separates memorization of training examples from convergence onto
GPT-4's low-entropy TinyStories templates:

| Turn | Prompt (`You >`) | Against seen `392.0M` `train` (`2.41x` passes) | Against **unseen** `21.5M` `valid` (`0.00x` passes) |
| ---: | --- | --- | --- |
| 1 | `Hi I'm James.` (`677` chars, `23` factors) | Max LCS = **68c**, `>= 48c` = 33%, novel 32-grams = 56.2% | Max LCS = **68c** *(identical substring)*, `>= 48c` = 24%, novel 32-grams = 73.8% |
| 2 | `Are you alright little one?` (`469` chars, `18` factors) | Max LCS = **70c**, `>= 48c` = 16%, novel 32-grams = 76.9% | Max LCS = **63c** *(same clause)*, `>= 48c` = 16%, novel 32-grams = 85.8% |

**Turn 1 (`400 MB`) — `You > Hi I'm James.`**

**<ins>Once upon a time, there was an adorable little boy named Tim. </ins>**<sub>62c·2×</sub> **∣** **<ins>He loved to play with his toy cars and trucks in the </ins>**<sub>53c·1×</sub> **∣** <ins>park. One day, he found a big red ball </ins><sub>39c·1×</sub> **∣** <ins>in his yard. Tim thought it would be fun to </ins><sub>44c·7×</sub> **∣** <ins>use the red ball to </ins><sub>20c·1×</sub> **∣** <ins>play with. Tim started to p</ins><sub>27c·4×</sub> **∣** <ins>ush the ball around and </ins><sub>24c·1×</sub> **∣** <ins>catch it. Suddenly, the ball went into </ins><sub>39c·1×</sub> **∣** the hole! It <sub>13c·8×</sub> **∣** hit a tall tree <sub>16c·1×</sub> **∣** <ins>and broke a window. The window </ins><sub>31c·1×</sub> **∣** <ins>fell down and it broke</ins><sub>22c·1×</sub> **∣** <ins> into many pieces. Tim was very sad. He </ins><sub>40c·6×</sub> **∣** <ins>tried to fix the broken </ins><sub>24c·46×</sub> **∣** <ins>window, but it did not </ins><sub>23c·2×</sub> **∣** work. His mom sa<sub>16c·7×</sub> **∣** <ins>w him and came over. She saw the </ins><sub>33c·2×</sub> **∣** <ins>broken window and said, "</ins><sub>25c·3×</sub> **∣** Tim, you need to fi<sub>19c·5×</sub> **∣** x your hand.<sub>12c·1×</sub> **∣** <ins> You must be more careful next time</ins><sub>35c·2×</sub> **∣** <ins>." Tim nodded and promised to be more careful</ins><sub>45c·3×</sub> **∣**  with his toys.<sub>15c·3272×</sub>

**Turn 2 (`400 MB`) — `You > Are you alright little one?`**

Here he <sub>8c·8×</sub> **∣** <ins>woke up in the morning. T</ins><sub>25c·1×</sub> **∣** <ins>he sky was blue and it was a </ins><sub>29c·1×</sub> **∣** happy day for the <sub>18c·26×</sub> **∣** **<ins>sun. But then, something unexpected happened! A big wind came and </ins>**<sub>66c·1×</sub> **∣** <ins>took her back to the ground. </ins><sub>29c·2×</sub> **∣** <ins>She ran back to her house and st</ins><sub>32c·1×</sub> **∣** arted to climb. In<sub>18c·3×</sub> **∣** <ins>side, she found many pretty things</ins><sub>34c·1×</sub> **∣** <ins>. The sun shined on the w</ins><sub>25c·2×</sub> **∣** alls, and soon <sub>15c·1×</sub> **∣** <ins>the door was full of </ins><sub>21c·1×</sub> **∣** <ins>bright colors. The sun s</ins><sub>24c·1×</sub> **∣** <ins>miled and said, "Thank you, wind!" </ins><sub>35c·2×</sub> **∣** Now, the sun had <sub>17c·2×</sub> **∣** <ins>two friends who loved t</ins><sub>23c·41×</sub> **∣** <ins>he sky. They played together every day</ins><sub>38c·1×</sub> **∣**  in the sky.<sub>12c·19457×</sub>

Reproduce both audits and all three PNG figures (`figures/chat_r2_08_curve.png`,
`figures/chat_r2_08_provenance.png`, and
`figures/chat_r2_08_400mb_provenance.png`):

```sh
python3 experiments/trace_provenance.py
python3 experiments/trace_provenance.py --markdown
```

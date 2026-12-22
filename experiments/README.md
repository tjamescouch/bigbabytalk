# `experiments/` — Metal Sweeps, 1-Hour Training, and Verbatim Provenance

Scripts in this folder run the empirical studies summarized in the root
[`README.md`](../README.md) and [`docs/PROTOTYPING.md`](../docs/PROTOTYPING.md):

| Script | Purpose |
| --- | --- |
| [`sweep_sel2metal.py`](sweep_sel2metal.py) | Round 1 & Round 2 unchunked `sel2metal` Apple Silicon GPU convergence sweeps (`--suite quick` / `all`, `--model bpe` / `char`, `--seeds 0,1,2`, `--verify-numpy`) |
| [`plot_prototyping.py`](plot_prototyping.py) | Re-renders [`figures/sel_prototyping_preliminary.png`](../figures/sel_prototyping_preliminary.png) from `artifacts/sweeps/` receipts (with verified 3-seed fallbacks) |
| [`train_and_chat.py`](train_and_chat.py) | Wall-clock WSD-3 trainer and KV-cached streaming REPL for `r2_08` (`ALiBi + RMSNorm + SwiGLU`); activates `User:`/`Baby:` chat SFT & chat REPL strictly on native dialogue corpora (`oasst2`, `simplewiki`) and raw `Prompt >` completion on prose corpora |
| [`fetch_tinystories.py`](fetch_tinystories.py) | Pre-downloads and constant-RAM-shards TinyStories slices (`--max-mb 400`, `--full`) or license-clean human dialogue/Q&A corpora (`--corpus oasst2`, `--corpus simplewiki`) |
| [`trace_provenance.py`](trace_provenance.py) | Computes exact greedy LZ77 verbatim factors & per-character max training-set spans on generated text, and renders the separate TinyStories (`chat_r2_08_*.png`) and OASST2 (`chat_r2_08_oasst2_*.png`) figures |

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

## 2. `train_and_chat.py` & `fetch_tinystories.py`: corpus tiers, REPL modes, and pass counts

`train_and_chat.py` adapts both its final 20% cooldown schedule and its REPL
framing to what the dataset natively supports:

- **Raw prose corpora** (`valid`, `train`, `full` TinyStories, or plain-text `--input` files) run 100% raw pretraining (`P1-warmup -> P1-peak -> P1-cool -> P1-cosine`, zero synthetic chat prompts or canned greetings) and launch the REPL in `Prompt >` text-completion mode.
- **Native dialogue corpora** (`oasst2`, `simplewiki` / `instruct`, or `--input` files with `User:` / `Baby:` turns) run `P2-chat-sft` on real human turns during the final 20% cosine cooldown and launch the REPL in `You >` / `Baby >` chat mode.

| Command | Raw corpus | Source & license (downloaded to `~/.cache/sel`, never in git) | Default REPL mode & checkpoint dir |
| --- | ---: | --- | --- |
| `python3 experiments/train_and_chat.py --minutes 60` | `22.5 MB` | `TinyStoriesV2-GPT4-valid` (`CDLA-Sharing-1.0`, ~45x passes/hr) | `Prompt >` (`checkpoints/chat_r2_08`) |
| `python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60` | `400 MB` | `TinyStoriesV2-GPT4-train` slice (`CDLA-Sharing-1.0`, ~2.4x passes/hr) | `Prompt >` (`checkpoints/chat_r2_08_train`) |
| `python3 experiments/train_and_chat.py --corpus full --minutes 60` | `2.23 GB` | `TinyStoriesV2-GPT4-train` full (`CDLA-Sharing-1.0`, `< 0.5x` pass/hr) | `Prompt >` (`checkpoints/chat_r2_08_train`) |
| `python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12` | `54.4 MB` `.gz` | **100% human-authored** `OpenAssistant/oasst2` multi-turn Q&A/reasoning (**`Apache-2.0`**, ~8x passes in 12 min on M3 Ultra) | `You >` / `Baby >` (`checkpoints/chat_r2_08_oasst2`) |
| `python3 experiments/train_and_chat.py --corpus simplewiki --preset large --minutes 60` | `~430 MB` `.bz2`/`.gz` | **100% human-authored** Simple English Wikipedia (`CC-BY-SA-4.0`) + `oasst2` (`Apache-2.0`) + `databricks-dolly-15k` (`CC-BY-SA-3.0`) | `You >` / `Baby >` (`checkpoints/chat_r2_08_simplewiki`) |

*License audit note:* `allenai/soda` (distilled from OpenAI `text-davinci-002`/`003`, subject to OpenAI API Terms of Use) and `HuggingFaceTB/smoltalk` / `smol-smoltalk` (generated from `Llama-3.1-405B-Instruct` under Meta's Llama 3.1 Community License derivative-naming rules plus `OpenHermes-2.5` GPT-4 outputs) are intentionally excluded. No third-party datasets or tokenized shards are stored or redistributed in this repository; downloads go directly to the user's local `~/.cache/sel/` and gitignored `artifacts/`.

Corpora larger than `64 MB` use a two-pass constant-RAM streaming tokenizer and
rotate `8M`-token (`~25 MB`) `memmap` slices across `sel2metal` chunks so the
trainer sweeps linearly across hundreds of millions of tokens without cycling.

Inside the REPL, slash commands control decoding, mode switching, live
provenance inspection, and optional Continual Predictive-Sentiment GRPO
(`--continual-rl`, active strictly on dialogue-trained checkpoints):

- `/trace` (or `/trace <custom text>`): decomposes the last output into exact greedy verbatim factors against `train.u16.bin`
- `/raw [prompt]` and `/chat`: toggle between raw continuation and `User:` / `Baby:` dialogue framing
- `/rl`, `/predict`, `/good [note]`, `/bad [note]`: inspect continual GRPO buffer/KL/`nats/char` trust-region status, view `Baby`'s `G` predicted `User:` continuations from the last turn, or apply explicit sentiment reinforcement
- `/temp <T>`, `/top_p <P>`, `/rep <R>`, `/tokens <N>`, `/reset`, `/quit`

```sh
python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12 --continual-rl
python3 experiments/train_and_chat.py --chat-only --ckpt checkpoints/chat_r2_08_oasst2 --continual-rl --rl-group-size 6
```

## 3. Verbatim training-data provenance on the 1-hour TinyStories `valid`-split session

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

## 4. Verbatim provenance & unseen-split control on the TinyStories `400 MB` (`2.41x` passes) session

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

## 5. Verbatim provenance & overfitting audit on 100% human dialogue (`OpenAssistant/oasst2`, `4.20M` weights, `45.24x` passes)

 Kept separate from the TinyStories receipts above (`figures/chat_r2_08_oasst2_curve.png`
and `figures/chat_r2_08_oasst2_provenance.png`), running
`python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 60`
trains `r2_08` `large` (`4,201,816` weights, `L = 256`, `V = 2,048`, `3.05`
chars/token) on `4,768` 100%-human English conversation trees from
`OpenAssistant/oasst2` (`Apache-2.0`, `15,369,756` raw training chars /
`15,373,734` whitespace-flattened chars, step `27,826`,
`weights_sha256 = f176cba30a75d7eed797d38421565aedc5099e5950058728ac2c8fcd973d2d2e`).

Held-out loss reaches its minimum at **`10m 45s` (`step 4,984`, `8.10` passes)**:
**`val = 1.0049 nats/char` (`1.450 bpc`)**, **`chat_val = 0.9913`**, before
climbing across the remaining `37` passes to `val = 1.2484` (`chat_val = 1.2290`,
untouched `float64` `test = 1.3836 nats/char` / `1.9961 bpc`). Even after
`45.24` passes, scoring the unedited 5-turn REPL session against all `15.37M`
seen training characters (and against the unseen `0.96M`-character `val + test`
holdout) shows **zero `>= 48`-character verbatim runs**:

| Turn | Prompt (`You >`) | Reply chars | Greedy LZ factors | Seen `train` max LCS (`15.37M` c) | Unseen `val+test` max LCS (`0.96M` c) | Chars in `>= 48c` spans | Novel 16-grams | Novel 32-grams |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Hi. I'm James.` | 64 | 5 | **23c** (`" are you interested in?"`) | **22c** | **0%** (`0 / 64`) | 73.5% | **100.0%** |
| 2 | `Around 150lbs usually.` | 559 | 62 | **38c** (`"s important to consider the following "`) | **28c** | **0%** (`0 / 559`) | 78.7% | **97.5%** |
| 3 | `Are you OK little one?` | 304 | 29 | **22c** (`" for the rest of your "`) | **16c** | **0%** (`0 / 304`) | 89.3% | **100.0%** |
| 4 | `Say goodnight!` | 26 | 2 | **17c** (`"You are welcome, "`) | **15c** | **0%** (`0 / 26`) | 81.8% | **100.0%** |
| 5 | `Bye.` | 165 | 12 | **34c** (`" Can you please provide me with a "`) | **28c** | **0%** (`0 / 165`) | 68.0% | **97.0%** |

### Full greedy verbatim splice breakdown (`oasst2`, Turns 1–5)

**Turn 1 (`oasst2`) — `You > Hi. I'm James.`**

Hey there, <sub>11c·10×</sub> **∣** what is a w<sub>11c·1×</sub> **∣** eight of p<sub>10c·2×</sub> **∣** eople who are <sub>14c·49×</sub> **∣** you interested in?<sub>18c·4×</sub>

**Turn 2 (`oasst2`) — `You > Around 150lbs usually.`**

Okay! Thank<sub>11c·2×</sub> **∣**  you for the com<sub>16c·10×</sub> **∣** ments that <sub>11c·111×</sub> **∣** you did <sub>8c·16×</sub> **∣** Note: You<sub>9c·9×</sub> **∣** Tube.<sub>5c·16×</sub> **∣** com h<sub>5c·1×</sub> **∣** ttps://www.u<sub>12c·7×</sub> **∣** rls.<sub>4c·18×</sub> **∣** googleapis.com/<sub>15c·10×</sub> **∣** beginners-<sub>10c·5×</sub> **∣** the-<sub>4c·132×</sub> **∣** Fi-<sub>3c·3×</sub> **∣** MBS<sub>3c·41×</sub> **∣** D - D<sub>5c·1×</sub> **∣** razm<sub>4c·28×</sub> **∣** ablo<sub>4c·8×</sub> **∣** y.go<sub>4c·1×</sub> **∣** ating or a<sub>10c·1×</sub> **∣**  250<sub>4c·48×</sub> **∣** d girl i<sub>8c·3×</sub> **∣** <ins>s a highly individualized </ins><sub>26c·2×</sub> **∣** <ins>training method, and </ins><sub>21c·1×</sub> **∣** <ins>it's important to consider the </ins><sub>31c·16×</sub> **∣** following b<sub>11c·18×</sub> **∣** iases<sub>5c·139×</sub> **∣** : - **Use<sub>9c·2×</sub> **∣** <ins> a variety of unique and </ins><sub>25c·1×</sub> **∣** genetic makeup <sub>15c·1×</sub> **∣** (pe<sub>3c·28×</sub> **∣** cific mod<sub>9c·16×</sub> **∣** ifications<sub>10c·223×</sub> **∣** )** - <sub>6c·7×</sub> **∣** **Elect<sub>7c·5×</sub> **∣** ** (A<sub>5c·6×</sub> **∣** ttack on <sub>9c·22×</sub> **∣** Bern<sub>4c·19×</sub> **∣**  English<sub>8c·346×</sub> **∣** ): The m<sub>8c·2×</sub> **∣** ost common <sub>11c·124×</sub> **∣** Industries a<sub>12c·2×</sub> **∣** <ins>re familiar with the </ins><sub>21c·6×</sub> **∣** Honka<sub>5c·17×</sub> **∣** pso<sub>3c·60×</sub> **∣** s in F<sub>6c·20×</sub> **∣** ebruary 1<sub>9c·5×</sub> **∣** 7th J<sub>5c·3×</sub> **∣** ohn Wayne. <sub>11c·1×</sub> **∣** "The Lottery" by <sub>17c·7×</sub> **∣** Richard Da<sub>10c·4×</sub> **∣** vid G<sub>5c·1×</sub> **∣** uard <sub>5c·32×</sub> **∣** Musli<sub>5c·17×</sub> **∣** n Tra<sub>5c·21×</sub> **∣** zma <sub>4c·1×</sub> **∣** (1916<sub>5c·2×</sub> **∣** ): This c<sub>9c·6×</sub> **∣** lassic te<sub>9c·2×</sub> **∣** ndencies include<sub>16c·1×</sub> **∣** s the Ca<sub>8c·5×</sub> **∣** rnatic <sub>7c·2×</sub> **∣** anim<sub>4c·1050×</sub>

**Turn 3 (`oasst2`) — `You > Are you OK little one?`**

<ins>Okay, let me try to </ins><sub>20c·2×</sub> **∣** write a poem<sub>12c·5×</sub> **∣** ! "Th<sub>5c·7×</sub> **∣** orra<sub>4c·6×</sub> **∣** s", I <sub>6c·2×</sub> **∣** needed to stop <sub>15c·1×</sub> **∣** at the grou<sub>11c·2×</sub> **∣** nd and g<sub>8c·20×</sub> **∣** ave me some <sub>12c·1×</sub> **∣** time. The l<sub>11c·5×</sub> **∣** ast thing <sub>10c·5×</sub> **∣** sounds is <sub>10c·2×</sub> **∣** delighted to he<sub>15c·1×</sub> **∣** r. It was<sub>9c·12×</sub> **∣** n't easy, but it <sub>17c·1×</sub> **∣** wasn't eas<sub>10c·2×</sub> **∣** ily under<sub>9c·8×</sub> **∣** water. You <sub>11c·3×</sub> **∣** won't be <sub>9c·28×</sub> **∣** out here, <sub>10c·1×</sub> **∣** you remember th<sub>15c·9×</sub> **∣** at we can h<sub>11c·2×</sub> **∣** ide for the <sub>12c·6×</sub> **∣** rest of your <sub>13c·8×</sub> **∣** way." <sub>6c·1×</sub> **∣** But no <sub>7c·2×</sub> **∣** longer g<sub>8c·1×</sub> **∣** ot there, <sub>10c·1×</sub> **∣** so much.<sub>8c·8×</sub>

**Turn 4 (`oasst2`) — `You > Say goodnight!`**

You are welcome, <sub>17c·2×</sub> **∣** thank you<sub>9c·167×</sub>

**Turn 5 (`oasst2`) — `You > Bye.`**

No problem! If <sub>15c·5×</sub> **∣** my friend! <sub>11c·3×</sub> **∣** <ins>Can you please provide me with a </ins><sub>33c·2×</sub> **∣** <ins>list of numbers and </ins><sub>20c·2×</sub> **∣** for some ex<sub>11c·1×</sub> **∣** ample sentences<sub>15c·8×</sub> **∣** ? Thank you! <sub>13c·7×</sub> **∣** I hope these <sub>13c·51×</sub> **∣** more el<sub>7c·33×</sub> **∣** igible to <sub>10c·9×</sub> **∣** understand be<sub>13c·2×</sub> **∣** low.<sub>4c·132×</sub>

Reproduce all provenance audits or regenerate only the standalone OASST2
figures:

```sh
python3 experiments/trace_provenance.py
python3 experiments/trace_provenance.py --oasst2-only
python3 experiments/trace_provenance.py --markdown
```

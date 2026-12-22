# Public-domain theatre as dialogue pretraining (`113` CC0 plays)

Instruction-tuned assistant corpora (`oasst2`) teach Q&A framing, but they are
full of crowdworker meta-disclaimers (*"As an AI language model..."*), markdown
bullet lists, and hallucinated URLs. Plays are pure multi-turn human speech:
characters argue, question, interrupt, and answer one another directly.

[`bigbabytalk/standard_ebooks.py`](../../bigbabytalk/standard_ebooks.py) audits
and parses **116** drama repositories from
[Standard Ebooks](https://standardebooks.org/subjects/drama), verifying
programmatically that every play carries an explicit **`CC0 1.0 Universal`**
public-domain dedication + US Public Domain source status before extracting
`41,717` dialogue blocks across **`113` prose plays** (`101 train / 6 val / 6 test`
disjoint whole plays, `15.81M` pure dialogue characters).

```math
\ell_{\mathrm{val}}(\text{step } 1{,}719,\; 2.71\times\text{ passes}) \;=\; 1.1647\ \mathrm{nats/char}\ (1.680\ \mathrm{bpc}),
\qquad
\max_{t \in \{1..3\}} \mathrm{LCS}(a_t,\, T_{\mathrm{train}}) \;=\; 25\ \text{chars}
```

```sh
python3 experiments/fetch_tinystories.py --corpus plays
python3 experiments/train_and_chat.py --corpus plays --preset large --minutes 20
python3 experiments/trace_provenance.py --plays-only
```

<img src="plays.png" width="880" alt="20-minute Apple M3 Ultra training and multi-epoch generalization curve on 113 CC0 Standard Ebooks plays">

## 1. License audit & dialogue extraction (`CC0-1.0` only)

Before building `standard_ebooks_drama_v1.jsonl`, three candidate sources were
audited and filtered:

- **Excluded (`allenai/soda`, `HuggingFaceTB/smoltalk`):** synthetic dialogues
  distilled from OpenAI `text-davinci-003` / `GPT-4` or `Llama-3.1-405B-Instruct`
  (subject to upstream Terms of Use / derivative-naming restrictions, and not
  human writing).
- **Excluded (`DraCor` `engdracor` / `shakedracor`):** TEI XML markup licensed
  under **`CC BY-NC 4.0`** (non-commercial restriction) or **`CC BY-SA`**.
- **Accepted (`Standard Ebooks` Drama, `116 / 116` repos verified `CC0-1.0`):**
  `verify_se_cc0_license()` inspects both `src/epub/content.opf` and
  `src/epub/text/uncopyright.xhtml` in every archive, requiring explicit
  `creativecommons.org/publicdomain/zero/1.0` + US Public Domain declarations
  and rejecting any `by-nc` or `by-sa` clause.

Structural `z3998:drama` XHTML parsing walks each play in OPF `<spine>` reading
order (so `act-2.xhtml` always follows `act-1.xhtml`), strips standalone and
inline `z3998:stage-direction` and footnote `noteref` elements while preserving
trailing XML `.tail` speech, normalizes `U+2060` word-joiner em-dashes, and
(`--corpus plays`) filters out `z3998:verse` poetic stanzas to keep natural
conversational prose (`Aristophanes`, `Chekhov`, `Galsworthy`, `Gogol`, `Ibsen`,
`Maugham`, `O'Neill`, `Shaw`, `Strindberg`, `Synge`, `Wilde`, and prose scenes
across `113` plays).

| Split (disjoint whole plays) | Plays | Dialogue characters | `V = 2048` pretrain tokens (`3.05` c/tok) | Multi-turn `User:` / `Baby:` SFT tokens |
| --- | ---: | ---: | ---: | ---: |
| `train` | `101` | `15,806,540` | `5,192,054` | `3,649,984` |
| `val` | `6` | `~320,000` | `107,011` | `75,840` |
| `test` *(untouched until exit)* | `6` | `~320,000` | `103,759` | — |

---

## 2. The `2.71x`-pass generalization elbow (`03:48` on M3 Ultra)

Training `r2_08` `large` (`4,201,816` weights, $L = 256, d_m = 256, N_L = 4, d_{hg} = 683$)
at `~124 ms/step` ($B = 32$, `25.0k` chars/step) across a 20-minute budget
exposes the exact multi-epoch crossover on a `15.8 MB` human dialogue corpus:

| Milestone | Wall time | Step | Chars read (passes) | Train ($\mathrm{nats/c}$) | Disjoint-play `val` ($\mathrm{nats/c}$ / $\mathrm{bpc}$) | `User:`/`Baby:` `chat_val` | Sampled reply (`Why does ice float on liquid water?`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Warmup exit | `00:33` | `171` | `4.3M` (`0.27x`) | `1.1176` | `1.3197` / `1.904` | `1.3334` | *"I can't not."* |
| 1st pass | `01:45` | `741` | `18.5M` (`1.17x`) | `0.9552` | `1.1900` / `1.717` | `1.2040` | *"It's not my fault. I'm afraid I can't be able to talk."* |
| **`val` minimum** | **`03:48`** | **`1,719`** | **`43.0M` (`2.71x`)** | **`0.8875`** | **`1.1647` / `1.680`** | **`1.1832`** | *"You may; and you are not a gentleman; I am a man of honor..."* |
| Mid-peak drift | `09:45` | `4,545` | `113.6M` (`7.17x`) | `0.6915` | `1.2019` / `1.734` | `1.2190` | *"Well, what is it then?"* |
| `P1-cool` (`0.33x` LR) | `16:14` | `7,636` | `190.9M` (`12.05x`) | `0.6412` | `1.2803` / `1.847` | `1.3013` | *"I am a faithful man."* |
| Final `P2-chat-sft` | `20:02` | `9,358` | `234.0M` (`14.77x`) | `0.6749` | `1.3515` / `1.950` | `1.3828` | Untouched `float64` **`test = 1.2701 nats/c` (`1.8323 bpc`)** |

At `3.76` training characters per parameter (`15.81M / 4.20M`), **`~2.7` passes
(`~4 minutes` on M3 Ultra, `--steps 1800` or `--minutes 4`)** hits peak
generalization across unseen plays (`1.1647 nats/char`). Running `5.4x` longer
(`14.77x` passes) memorizes play-specific diction (`train` falls `0.89 -> 0.67`)
while `val` drifts upward by `+0.187 nats/char`.

---

## 3. Exact greedy LZ77 provenance on the unedited REPL session

Even after **`14.77` passes** (`step 9,358`,
`weights_sha256 = df8d3ee1323d2588260c2c8630a91213d739d9db86ad06b0df4e5a940859f952`),
decomposing the unedited 3-turn REPL transcript against all `15,806,540`
training characters shows **zero** verbatim runs $\ge 32$ characters
(`max = 25c`) and **`100.0%` novel 32-grams on every turn**:

<img src="plays_provenance.png" width="880" alt="Unedited 3-turn REPL session on CC0 Standard Ebooks Drama shaded by verbatim training-data span length">

| Turn | Prompt (`You >`) | Reply chars | Greedy LZ factors | Seen `train` max LCS (`15.81M` c) | Unseen `val+test` max LCS (`0.64M` c) | Chars in `>= 48c` spans | Novel 16-grams | Novel 32-grams |
| ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | `How are you Baby?` | 37 | 2 | **21c** (`"! I wish I were dead!"`) | **15c** (`" I wish I were "`) | **0%** (`0 / 37`) | 50.0% | **100.0%** |
| 2 | `Oh?` | 221 | 19 | **25c** (`"s are with them. You are "`) | **19c** (`". You are the best "`) | **0%** (`0 / 221`) | 78.6% | **100.0%** |
| 3 | `My name is James` | 364 | 30 | **24c** (`"re making fun of me. You"`) | **19c** (`". You are the best "`) | **0%** (`0 / 364`) | 86.0% | **100.0%** |

Every **`∣`** marks an exact character offset where **zero** plays in the
101-play training split continue the preceding phrase:

**Turn 1 (`plays`) — `You > How are you Baby?`**

Oh, my poor head! I<sub>19c·5×</sub> **∣**  wish I were dead!<sub>18c·7×</sub>

**Turn 2 (`plays`) — `You > Oh?`**

The life of this <sub>17c·4×</sub> **∣** house is l<sub>10c·1×</sub> **∣** ike a sto<sub>9c·13×</sub> **∣** ck. It's <sub>9c·6×</sub> **∣** real to <sub>8c·8×</sub> **∣** be known as th<sub>14c·2×</sub> **∣** e sun in <sub>9c·5×</sub> **∣** a cage, <sub>8c·4×</sub> **∣** and a peasant<sub>13c·2×</sub> **∣** , or a s<sub>8c·17×</sub> **∣** aint. The<sub>9c·3×</sub> **∣** re's no l<sub>9c·11×</sub> **∣** iving creature <sub>15c·10×</sub> **∣** in it, and no<sub>13c·2×</sub> **∣**  one knows what <sub>16c·2×</sub> **∣** human beings a<sub>14c·2×</sub> **∣** <ins>re with them. You are </ins><sub>22c·2×</sub> **∣** the best you <sub>13c·6×</sub> **∣** take.<sub>5c·112×</sub>

**Turn 3 (`plays`) — `You > My name is James`**

Stephen: you<sub>12c·2×</sub> **∣** <ins>'re making fun of me</ins><sub>20c·3×</sub> **∣** . You are the best <sub>19c·2×</sub> **∣** I simply will not <sub>18c·7×</sub> **∣** think of when <sub>14c·4×</sub> **∣** your voices. <sub>13c·2×</sub> **∣** Take care: <sub>11c·6×</sub> **∣** if one has <sub>11c·5×</sub> **∣** <ins>nothing else to do, </ins><sub>20c·2×</sub> **∣** let him see <sub>12c·6×</sub> **∣** what can be <sub>12c·10×</sub> **∣** allowed. B<sub>10c·1×</sub> **∣** ut it must be <sub>14c·6×</sub> **∣** born for <sub>9c·11×</sub> **∣** country. B<sub>10c·36×</sub> **∣** esides, they don't <sub>19c·3×</sub> **∣** exist, wh<sub>9c·2×</sub> **∣** y are they not<sub>14c·1×</sub> **∣** ? Because the <sub>14c·4×</sub> **∣** latest <sub>7c·57×</sub> **∣** centurions, <sub>12c·4×</sub> **∣** or the stage <sub>13c·2×</sub> **∣** of death, <sub>10c·19×</sub> **∣** have you any <sub>13c·21×</sub> **∣** more wi<sub>7c·54×</sub> **∣** fe than <sub>8c·14×</sub> **∣** her own th<sub>10c·2×</sub> **∣** an the ve<sub>9c·4×</sub> **∣** il of a<sub>7c·26×</sub> **∣** nother?<sub>7c·26×</sub>

Even Turn 1's melodramatic sigh (*"Oh, my poor head! I wish I were dead!"*) is
stitched from two separate common stage idioms (`"Oh, my poor head! I"`, `5×`
across the 101 plays, and `" wish I were dead!"`, `7×`) that never occur
together in any training play. Compared against [`oasst2/`](../oasst2/README.md),
training on plays eliminates `"As an AI language model..."` refusals and
markdown/URL artifacts completely, trading encyclopedic Q&A knowledge for crisp
conversational turn-taking and theatrical voice.

## The checks

- **Programmatic `CC0-1.0` gate:** `verify_se_cc0_license()` fails closed on any
  missing OPF/uncopyright declaration or any `CC BY-NC` / `CC BY-SA` string,
  writing per-play license receipts to `~/.cache/sel/standard_ebooks_drama_v1.provenance.json`.
- **Whole-play split isolation:** `101 / 6 / 6` split partitions complete plays
  by deterministic SHA-256 hash so character names and recurring catchphrases do
  not leak across `train`, `val`, and `test`.
- **Independent `float64` referee:** untouched `test` split (`6` unseen plays)
  re-evaluated in pure `float64` NumPy at exit (`1.2701 nats/char`, `1.8323 bpc`).

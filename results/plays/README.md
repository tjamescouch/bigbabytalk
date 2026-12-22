# Public-domain theatre as dialogue pretraining (`113` CC0 plays, single run)

Crowdworker assistant corpora (`oasst2`) use Q&A framing and often include
meta-disclaimers (*"As an AI language model..."*), markdown lists, and URLs.
Plays provide multi-turn dialogue directly as character speech.

[`bigbabytalk/standard_ebooks.py`](../../bigbabytalk/standard_ebooks.py)
(`verify_se_cc0_license`, `extract_play_dialogue_blocks`) checks **116** drama
repositories from [Standard Ebooks](https://standardebooks.org/subjects/drama)
(human-authored pre-1929 US public-domain plays according to Standard Ebooks'
OPF metadata), requiring an explicit `CC0 1.0 Universal` dedication + US Public
Domain source status before extracting `41,717` dialogue blocks across **`113`
prose plays** (`101 train / 6 val / 6 test` disjoint whole plays, `15.81M`
dialogue characters).

```math
\ell_{\mathrm{val}}(\text{step } 1{,}719,\; 2.71\times\text{ passes}) \;=\; 1.165\ \mathrm{nats/char}\ (1.680\ \mathrm{bpc}),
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

Three candidate dialogue sources were audited before building
`standard_ebooks_drama_v1.jsonl`:

- **Excluded (`allenai/soda`, `HuggingFaceTB/smoltalk`):** synthetic dialogues
  distilled from OpenAI `text-davinci-003` / `GPT-4` or `Llama-3.1-405B-Instruct`.
- **Excluded (`DraCor` `engdracor` / `shakedracor`):** TEI XML markup licensed
  under `CC BY-NC 4.0` or `CC BY-SA`.
- **Accepted (`Standard Ebooks` Drama, `116 / 116` repos passing `verify_se_cc0_license`):**
  checks `src/epub/content.opf` and `src/epub/text/uncopyright.xhtml` in every
  archive for `creativecommons.org/publicdomain/zero/1.0` + US Public Domain
  declarations and rejects any `by-nc` or `by-sa` clause.

`parse_se_drama_xhtml` walks each play in OPF `<spine>` reading order, strips
standalone and inline `z3998:stage-direction` and footnote `noteref` tags while
preserving trailing XML `.tail` speech, normalizes `U+2060` word-joiner
em-dashes, and (`--corpus plays`) filters out `z3998:verse` poetic stanzas to
keep prose dialogue (`Aristophanes`, `Chekhov`, `Galsworthy`, `Gogol`, `Ibsen`,
`Maugham`, `O'Neill`, `Shaw`, `Strindberg`, `Synge`, `Wilde`, and prose scenes
across `113` plays).

| Split (disjoint whole plays, `seed = 0`) | Plays | Dialogue characters | `V = 2048` pretrain tokens (`3.05` c/tok) | Multi-turn `User:` / `Baby:` SFT tokens |
| --- | ---: | ---: | ---: | ---: |
| `train` | `101` | `15,806,540` | `5,192,054` | `3,649,984` |
| `val` | `6` | `~215,000` | `70,381` | `70,381` |
| `test` *(untouched until exit)* | `6` | `~408,000` | `133,856` | — |

*(Measurement note: because `113` whole plays were partitioned randomly without
length stratification into `6` `val` plays and `6` `test` plays, `test` landed
with nearly twice as many tokens as `val`. Scored across all strided windows in
`float64` with autocorrelation-aware moving-block 95% bootstrap intervals at step
`9,358` (`bigbabytalk.reference.bootstrap_char_loss_interval`), `val` is `1.339`
`[1.288, 1.396]` across `548` windows while `test` is `1.277` `[1.243, 1.314]`
across `1,044` windows — the two intervals overlap (`[1.288, 1.314]`) once
within-play window correlation is accounted for, and `prepare_chat_workspace` now
stratifies whole plays by lexical era and length.)*

---

## 2. Single-run multi-epoch curve (`2.71x`-pass minimum at `03:48`)

Training `r2_08` `large` (`4,201,816` weights, $L = 256, d_m = 256, N_L = 4, d_{hg} = 683$,
single run, `seed = 0`) at `~124 ms/step` ($B = 32$, `25.0k` chars/step) for 20
minutes shows the crossover between learning dialogue structure and overfitting
the 101 training plays (`bigbabytalk.chat.eval_r2_08_loss_numpy`):

| Milestone (single run, `96`-win in-loop `val`) | Wall time | Step | Chars read (passes) | Train ($\mathrm{nats/c}$) | Disjoint-play `val` ($\mathrm{nats/c}$ / $\mathrm{bpc}$) | `User:`/`Baby:` `chat_val` | Sampled reply (`Why does ice float on liquid water?`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Warmup exit | `00:33` | `171` | `4.3M` (`0.27x`) | `1.118` | `1.320` / `1.904` | `1.333` | *"I can't not."* |
| 1st pass | `01:45` | `741` | `18.5M` (`1.17x`) | `0.955` | `1.190` / `1.717` | `1.204` | *"It's not my fault. I'm afraid I can't be able to talk."* |
| Lowest `val` | `03:48` | `1,719` | `43.0M` (`2.71x`) | `0.888` | `1.165` / `1.680` | `1.183` | *"You may; and you are not a gentleman; I am a man of honor..."* |
| Mid-peak drift | `09:45` | `4,545` | `113.6M` (`7.17x`) | `0.692` | `1.202` / `1.734` | `1.219` | *"Well, what is it then?"* |
| `P1-cool` (`0.33x` LR) | `16:14` | `7,636` | `190.9M` (`12.05x`) | `0.641` | `1.280` / `1.847` | `1.301` | *"I am a faithful man."* |
| Final `P2-chat-sft` | `20:02` | `9,358` | `234.0M` (`14.77x`) | `0.675` | `1.351` (`96`w; full `1.339 [1.288, 1.396]`) | `1.383` | `test = 1.277 [1.243, 1.314]` (`1,044`w) |

At `3.76` training characters per parameter (`15.81M / 4.20M`), held-out `val`
reaches its minimum near `2.7` passes (`~4 minutes` on M3 Ultra) before rising by
`+0.187 nats/char` across `14.8` passes.

---

## 3. Greedy LZ77 provenance on three REPL turns (`step 9,358`)

Because this run pre-dated automatic `best.npz` saving, the interactive REPL
opened on the terminal `14.77x`-pass checkpoint (`step 9,358`,
`weights_sha256 = df8d3ee1323d2588260c2c8630a91213d739d9db86ad06b0df4e5a940859f952`).
Decomposing its three REPL turns with `bigbabytalk.provenance.trace_text_provenance`
against all `15,806,540` training characters finds no verbatim span $\ge 32$
characters (`max = 25c`) and `100.0%` novel 32-grams on all three replies:

<img src="plays_provenance.png" width="880" alt="Unedited 3-turn REPL session on CC0 Standard Ebooks Drama shaded by verbatim training-data span length">

| Turn | Prompt (`You >`) | Reply chars | Greedy LZ factors | Seen `train` max LCS (`15.81M` c) | Unseen `val+test` max LCS (`0.64M` c) | Chars in `>= 48c` spans | Novel 16-grams | Novel 32-grams |
| ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |
| 1 | `How are you Baby?` | 37 | 2 | `21c` (`"! I wish I were dead!"`) | `15c` (`" I wish I were "`) | `0%` (`0 / 37`) | 50.0% | `100.0%` |
| 2 | `Oh?` | 221 | 19 | `25c` (`"s are with them. You are "`) | `19c` (`". You are the best "`) | `0%` (`0 / 221`) | 78.6% | `100.0%` |
| 3 | `My name is James` | 364 | 30 | `24c` (`"re making fun of me. You"`) | `19c` (`". You are the best "`) | `0%` (`0 / 364`) | 86.0% | `100.0%` |

Every **`∣`** marks a character offset where no play in the 101-play training
split continues the preceding phrase:

**Turn 1 (`plays`) — `You > How are you Baby?`**

Oh, my poor head! I<sub>19c·5×</sub> **∣**  wish I were dead!<sub>18c·7×</sub>

**Turn 2 (`plays`) — `You > Oh?`**

The life of this <sub>17c·4×</sub> **∣** house is l<sub>10c·1×</sub> **∣** ike a sto<sub>9c·13×</sub> **∣** ck. It's <sub>9c·6×</sub> **∣** real to <sub>8c·8×</sub> **∣** be known as th<sub>14c·2×</sub> **∣** e sun in <sub>9c·5×</sub> **∣** a cage, <sub>8c·4×</sub> **∣** and a peasant<sub>13c·2×</sub> **∣** , or a s<sub>8c·17×</sub> **∣** aint. The<sub>9c·3×</sub> **∣** re's no l<sub>9c·11×</sub> **∣** iving creature <sub>15c·10×</sub> **∣** in it, and no<sub>13c·2×</sub> **∣**  one knows what <sub>16c·2×</sub> **∣** human beings a<sub>14c·2×</sub> **∣** <ins>re with them. You are </ins><sub>22c·2×</sub> **∣** the best you <sub>13c·6×</sub> **∣** take.<sub>5c·112×</sub>

**Turn 3 (`plays`) — `You > My name is James`**

Stephen: you<sub>12c·2×</sub> **∣** <ins>'re making fun of me</ins><sub>20c·3×</sub> **∣** . You are the best <sub>19c·2×</sub> **∣** I simply will not <sub>18c·7×</sub> **∣** think of when <sub>14c·4×</sub> **∣** your voices. <sub>13c·2×</sub> **∣** Take care: <sub>11c·6×</sub> **∣** if one has <sub>11c·5×</sub> **∣** <ins>nothing else to do, </ins><sub>20c·2×</sub> **∣** let him see <sub>12c·6×</sub> **∣** what can be <sub>12c·10×</sub> **∣** allowed. B<sub>10c·1×</sub> **∣** ut it must be <sub>14c·6×</sub> **∣** born for <sub>9c·11×</sub> **∣** country. B<sub>10c·36×</sub> **∣** esides, they don't <sub>19c·3×</sub> **∣** exist, wh<sub>9c·2×</sub> **∣** y are they not<sub>14c·1×</sub> **∣** ? Because the <sub>14c·4×</sub> **∣** latest <sub>7c·57×</sub> **∣** centurions, <sub>12c·4×</sub> **∣** or the stage <sub>13c·2×</sub> **∣** of death, <sub>10c·19×</sub> **∣** have you any <sub>13c·21×</sub> **∣** more wi<sub>7c·54×</sub> **∣** fe than <sub>8c·14×</sub> **∣** her own th<sub>10c·2×</sub> **∣** an the ve<sub>9c·4×</sub> **∣** il of a<sub>7c·26×</sub> **∣** nother?<sub>7c·26×</sub>

Turn 1 (*"Oh, my poor head! I wish I were dead!"*) combines two separate stage
phrases (`"Oh, my poor head! I"`, `5×`, and `" wish I were dead!"`, `7×`) that do
not appear consecutively in the training split. Unlike [`oasst2/`](../oasst2/README.md),
these three replies contain no `"As an AI language model..."` disclaimers or
markdown URLs, while adopting 19th/early-20th-century theatrical diction rather
than factual Q&A.

## The checks

- **Programmatic `CC0-1.0` gate (`bigbabytalk.standard_ebooks.verify_se_cc0_license`):**
  rejects any missing OPF/uncopyright declaration or any `CC BY-NC` / `CC BY-SA`
  string, writing per-play receipts to `~/.cache/sel/standard_ebooks_drama_v1.provenance.json`.
- **Whole-play split isolation (`bigbabytalk.chat.prepare_chat_workspace`):**
  `101 / 6 / 6` split partitions complete plays so character names from a play do
  not cross splits.
- **Independent `float64` referee (`bigbabytalk.chat.eval_r2_08_loss_numpy`):**
  re-evaluates `val` and `test` in `float64` NumPy.

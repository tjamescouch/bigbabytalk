# 100%-human assistant trees & `70M`-parameter scaling (`oasst2` & `simplewiki`)

Real human Q&A and encyclopedic prose carry more than twice the per-character
entropy of synthetic children's stories (`~1.0 nats/char` vs. `0.36–0.42 nats/char`).
Kept strictly separate from TinyStories, `train_and_chat.py` activates
`User:` / `Baby:` dialogue SFT and chat REPL framing **only** on 100%-human
corpora: `OpenAssistant/oasst2` (`Apache-2.0`), Simple English Wikipedia
(`CC-BY-SA-4.0`), `databricks-dolly-15k` (`CC-BY-SA-3.0`), and
[`plays/`](../plays/README.md) (`CC0-1.0`).

```math
\ell_{\mathrm{val}}(\text{oasst2},\; 8.1\times\text{ passes}) \;=\; 1.0049\ \mathrm{nats/char},
\qquad
\ell_{\mathrm{val}}(\text{simplewiki max},\; 70.04\mathrm{M}) \;=\; 0.9889\ \mathrm{nats/char}
```

```sh
python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12
python3 experiments/train_and_chat.py --corpus simplewiki --preset max --minutes 120
python3 experiments/trace_provenance.py --oasst2-only
```

<img src="oasst2.png" width="880" alt="1-hour Apple M3 Ultra training and multi-epoch overfitting curve on 100% human OpenAssistant OASST2">

## 1. Multi-epoch elbow vs. single-pass `70.04M` scaling

| Human dialogue run (`r2_08` on M3 Ultra `metal-f32`) | Params $N$ | Corpus & license | Chars read (passes) | Best held-out `val` ($\mathrm{nats/c}$) | Best `chat_val` ($\mathrm{nats/c}$) | Untouched `float64` `test` | Max `>= 48c` verbatim |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `--corpus oasst2 --preset large` (`10:45` elbow) | `4,201,816` | `OpenAssistant/oasst2` (`4,768` trees, `Apache-2.0`) | `124.5M` (`8.10x`) | **`1.0049`** (`1.450 bpc`) | **`0.9913`** | — | **0%** |
| `--corpus oasst2 --preset large` (`60:00` overfit) | `4,201,816` | `OpenAssistant/oasst2` (`15.37M` train chars) | `695.4M` (`45.24x`) | `1.2484` (`1.801 bpc`) | `1.2290` | `1.3836` (`1.996 bpc`) | **0%** (max `38c`) |
| **`--corpus simplewiki --preset max`** (`120:05`) | **`70,036,224`** | `SimpleWiki` (`CC-BY-SA-4.0`) + `Dolly-15k` + `oasst2` | **`87.4M` (`0.20x`)** | **`0.9889`** (`1.427 bpc`) | **`0.9966`** | **`1.0283` (`1.4835 bpc`)** | **0%** |

On compact `15.37M`-character `oasst2` (`3.66` training characters per parameter
at `4.20M` weights), held-out `val` reaches its minimum at **`10:45`** (`step 4,984`,
`8.10x` passes) before climbing to `1.2484` across `45.24` passes — the same
small-corpus multi-epoch curve seen at `2.71x` passes on
[`plays/`](../plays/README.md). Scaling both corpus diversity (`~445M` human
characters in `simplewiki`) and model width (`70.04M` weights: $L = 256, d_m = 768,
N_H = 12, N_L = 9, d_{hg} = 2048, V = 4096$) eliminates multi-epoch drift and
pushes untouched `float64` `test` down to **`1.0283 nats/char` (`1.4835 bpc`)**
in 2 hours (`6,886` steps, `0.40` tokens/weight).

---

## 2. Exact greedy LZ77 provenance on `oasst2` (`45.24x` passes)

Even at the maximally overfit 60-minute `oasst2` checkpoint (`step 27,826`,
`weights_sha256 = f176cba30a75d7eed797d38421565aedc5099e5950058728ac2c8fcd973d2d2e`),
**zero** generated characters fall inside `>= 48`-character verbatim spans across
all `15,373,734` training characters:

<img src="oasst2_provenance.png" width="880" alt="Unedited 5-turn REPL session on OpenAssistant OASST2 shaded by verbatim training-data span length">

| Turn | Prompt (`You >`) | Reply chars | Greedy LZ factors | Seen `train` max LCS (`15.37M` c) | Unseen `val+test` max LCS (`0.96M` c) | Chars in `>= 48c` spans | Novel 16-grams | Novel 32-grams |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `Hi. I'm James.` | 64 | 5 | **23c** (`" are you interested in?"`) | **22c** | **0%** (`0 / 64`) | 73.5% | **100.0%** |
| 2 | `Around 150lbs usually.` | 559 | 62 | **38c** (`"s important to consider the following "`) | **28c** | **0%** (`0 / 559`) | 78.7% | **97.5%** |
| 3 | `Are you OK little one?` | 304 | 29 | **22c** (`" for the rest of your "`) | **16c** | **0%** (`0 / 304`) | 89.3% | **100.0%** |
| 4 | `Say goodnight!` | 26 | 2 | **17c** (`"You are welcome, "`) | **15c** | **0%** (`0 / 26`) | 81.8% | **100.0%** |
| 5 | `Bye.` | 165 | 12 | **34c** (`" Can you please provide me with a "`) | **28c** | **0%** (`0 / 165`) | 68.0% | **97.0%** |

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

## The checks

- **Conversation-tree split isolation:** `oasst2` splits entire multi-turn
  conversation trees (`message_tree_id`) into `90% train / 5% val / 5% test`
  so sibling responses to the same prompt never cross splits.
- **License gate:** `allenai/soda` and `HuggingFaceTB/smoltalk` are blocked by
  policy; every admitted corpus carries an explicit open human-authored license
  recorded in shard metadata.
- **Independent `float64` referee:** untouched `test` splits re-evaluated in
  pure `float64` NumPy (`1.0283 nats/char` on `70.04M` `simplewiki`).

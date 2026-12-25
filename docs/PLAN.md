# bigbabytalk: a plan

Status: proposal written 2026-12-19; status note updated 2026-12-23.
- **Built so far:** `sel2metal` Apple Silicon GPU execution, checkpoint save/resume, 64-bit (`> 2^31`) streaming shards, Ladder A Rungs `A0`, `A1` (both `char.sel` and `bpe.sel` selected `L = 128`, codified as `A1_SELECTED_CONTEXT_L = 128` across `A2`..`A4` in `bigbabytalk/rungs.py`), and all `4` single-pass `A2` sizes at `L = 128` (`2.93M -> 0.406`, `6.86M -> 0.360`, `23.01M -> 0.323`, `84.29M -> 0.295 nats/char`; 4-point `df = 1` fit `E_inf = 0.259`, recommending `N* = 40M`).
- **Still open in Ladder A:** multi-pass `A3` (`A3_40M` / `A3` at `L = 128`), `A4` (`L = 128`), longer-context controls (`--context 256` / `512`), and matched framework speed baselines.
- **Outside Ladder A:** `src/models/taught.sel` distillation (`results/silicon/`), dialogue runs (`results/plays/`, `results/oasst2/`), continual GRPO (`src/models/grpo.sel`, `results/grpo/`), and Dream-phase Step 0 (`src/models/dream.sel`, `docs/DREAM.md`) live on separate tracks and do not alter Ladder A's `src/models/char.sel` / `src/models/bpe.sel` progression.

babytalk's `talk` has one layer, 16 characters of context and 255 KB of
stories. It scores 1.497 nats per character. This plan asks how far the same
idea goes, a character model whose whole definition is an argmin you can read,
and what each step costs.

## The short answer

"The theoretical max" is set by the text, not the money. Past the point where a
bigger model has nothing left to learn from the corpus, funding buys nothing.
There are three such ceilings:

| ceiling | text | best model size | one training run | who can pay |
|---|---|---|---|---|
| **A. All of TinyStories** | 2.2 GB, read up to 4 times | 20M to 80M weights | about $10 rented, or a week on the Mac for the small end | anyone, today |
| **B. All openly licensed text** | Common Pile, 8 TB | about 100B | about $11M (about $2.5M with patching) | a grant or a lab |
| **C. All the open English web** | FineWeb, 15T tokens | about 900B | about $730M (about $170M with patching) | a handful of companies |

Recommendation: **do A now.** It needs engineering in sel, not funding.
Use it to decide whether a $10,000 step toward B is justified. Treat C as the
answer to the question, not as a goal.

Budget three times the run cost for sweeps, failures and restarts. For A that
is a few hundred dollars. These are GPU-hours only: B and C would also need
storage, networking and a team, none of which is priced here.

## What limits each ceiling

**The floor.** Some of every text is unpredictable, and no model gets below
that. For general English, estimates run from Shannon's 0.6 to 1.3 bits per
character to about 1.1 from neural models [1]. TinyStories should sit lower,
because a language model wrote it with a small vocabulary. Nobody publishes that
number per character, so ladder A measures it.

**The optimal size.** The Chinchilla result is that a fixed compute budget is best
split at about 20 tokens per weight; the corrected fit [2, 3] is what sized the
table. A token is about 4 characters, so that is 70 to 120 characters per weight.
Reading the same text up to four times is nearly as good as new text, and then the
gain fades [4].

**The character tax.** A character model reads about 4.2 times as many symbols
as a token model, so it costs about 4.2 times as much for the same text. Models
that group bytes into patches have matched token models at equal compute, up to
8B weights [5]. Below that the raw byte model starts behind and has to relearn
spelling [6]. For A the tax is small change and the plain model keeps the repo's
point. For B it is $8M, so patching stops being optional.

## Ladder A: the best storyteller there is

Same corpus family, same kind of program, more of everything. Each rung has a
gate, and the next starts only if it passes.

| rung | change | gate |
|---|---|---|
| A0 | `stories.sel` from the sel repo (1.4M weights, 128 characters) moves here unchanged | reproduces its 0.97 nats at 17M characters |
| A1 | context sweep: 128, 256, 512, 1024 at fixed size | pick the shortest context within 0.01 nats of the best. A story averages about 900 characters, so 1024 is the natural end |
| A2 | size sweep: 1.4M, 5M, 20M, 80M weights, each read once | the losses fall on a smooth curve. This measures TinyStories' own scaling law instead of borrowing one fitted to web text |
| A3 | the size A2 recommends, read four times | held-out loss is still falling, or has flattened, and we can say which |
| A4 | twice that size | **the ceiling.** It gains under 0.01 nats, or overfits |

A4 is the deliverable: a chart of loss against size that goes flat, with the
claim "this corpus has no more to teach". If it does not go flat, the size
estimate was wrong, and the plan says so and takes one more rung.

**Cost.** At 80M weights and four passes, 6 x weights x characters is 4.4e18
operations: about three H100-hours if the GPU runs at 40% of its peak. Small
models rarely reach that, so allow ten. On the M3 Ultra, at the 5.5e11 operations
a second sel sustains today, 20M weights and one pass takes 5 to 6 days.

## What must exist in sel first

Checked against sel as of today. Every item is a change to sel's core, so each
needs its own design and review. They come first because nothing above A1 works
without the first three.

| gap | today | needed for |
|---|---|---|
| **Save and resume** | parameters live in memory; a crash loses the run | A2 |
| **Corpora past 2^31 characters** | window indices are 32-bit in float32 mode. The 2,227,753,162-character file fails with an overflow error | A3, or use the 1.92 GB original |
| **A GPU run, tested** | all published timings are CPU | A2 in hours, not weeks |
| Half precision (bfloat16) | float64 or float32 only | the 40%-of-peak assumption |
| AdamW, gradient clipping | Adam and SGD with warm-up and cosine decay. A step rule can be written in sel | stable runs above about 20M |
| **More than one device** | single-GPU `sel2metal` chunks today; multi-node DiLoCo design specified in [`docs/DISTRIBUTED.md`](DISTRIBUTED.md) | anything past one GPU: fast `A4` / `70M+` sweeps ("Village Mode") and all of B |
| Streaming data | the whole corpus sits in memory | B |

Two rules while closing them:

- **The model stays readable.** Devices, precision and checkpoints belong in the
  `via` line or the compiler. If `net` has to mention a GPU, stop and redesign.
- **No hidden tax.** sel matched hand-written JAX per step at 1.4M weights. Each
  rung repeats that comparison at its own size.

## Ladder B: only if A earns it

Entry condition: A4 is done, two or more devices work ([`docs/DISTRIBUTED.md`](DISTRIBUTED.md)), and a run has survived
being killed and resumed.

| step | budget | size it buys | question it answers |
|---|---|---|---|
| B1 | $1,000 | 0.9B weights, characters | does sel hold up at 1B? |
| B2 | $10,000 | 3B | is a patched model better at equal cost? Both are trained, not argued |
| B3 | $100,000 | 10B | does the loss land on the curve B1 and B2 predict? |
| B4 | about $1M and up | 30B and beyond | only with a partner, and only if B3 landed within 5% |

A cheap outside yardstick for B1: nanochat reports GPT-2-level ability for about
$50 to $75 of GPU time [7]. A $1,000 character model that does not clearly beat
that has no practical case, only an expository one, and the write-up must say so.

The Common Pile [8] is the right corpus because everything in it is meant to be
openly licensed, which fits a repo that ships its text and its licence. Its
authors warn that some licence labels are wrong, so the model card must repeat
that.

## What is checked

babytalk's claim is an ordering of held-out losses that CI re-proves. That rule
survives scaling, though retraining on every push does not.

- **Clean held-out text.** `corpus.txt` here was cut from TinyStories'
  *validation* split. Any comparison between `talk` and a bigger model must drop
  those 297 stories from the test set first.
- **The ladder still holds.** Every rung must beat the one below it and the
  2-, 3- and 4-gram counts of the same text.
- **An independent forward pass.** Plain numpy, written from the formulas,
  reproduces the loss from the saved weights.
- **No parrots.** Report the longest run of characters each sample shares with
  the training text. A model that recites stories has not learned to write them.
- **Frozen weights in CI.** CI downloads a checkpoint by hash and re-measures
  the loss. A tiny version of the same program still trains from scratch.
- **Predictions first.** Each rung's expected loss is committed before it runs.

## Risks

| risk | what we do |
|---|---|
| The size estimates come from token models of web text | A2 measures the law for characters before money is spent |
| Loss improves but the stories do not | fix a set of 50 prompts now; read them blind at each rung |
| sel's start-up and compile time grow with depth | time the compile at A2; it is already 2.9 s for one layer |
| Rental prices move: quotes this month run from $2 to $12 an H100-hour | costs here scale in proportion. Re-quote before each step |
| Scale buries the point of the repo | the model must still fit on one page at every rung |

## Not in this plan

Chat tuning, safety tuning, or a released assistant (separate dialogue and
continual-GRPO experiments live outside Ladder A under `experiments/train_and_chat.py`
and `results/`). Other languages. Putting the big model on the chip:
[`babytalk/synth/`](https://github.com/tjamescouch/babytalk/tree/main/synth)
generates hardware for `babytalk`'s one-layer model, and nothing here makes that
hardware bigger. Silicon wants a small model taught by a larger one
([`src/models/taught.sel`](../src/models/taught.sel), [`results/silicon/`](../results/silicon/README.md)),
which is tracked separately from Ladder A.

## Decisions needed

1. Approve ladder A, and the sel changes in the first three rows of the gap table.
2. Rent a GPU for A2 to A4 (a few hundred dollars), or spend weeks of Mac time.
3. Does `bigbabytalk` live here as `src/big/`, or in its own repo? Its own repo
   keeps this one's "35 seconds on a laptop" promise true, and is the
   recommendation.

## How the numbers were made

- Best size: the weights at which the corrected fit
  `1.817 + 482 / N^0.3478 + 2085 / D^0.3658` gains equally from compute spent on
  size `N` and on tokens `D` [3].
- Operations: 6 x weights x characters read.
- Price: $3 per H100-hour, at 4e14 useful operations a second (40% of peak).
  Listed prices this month start near $2 and reach $12 at large clouds [9].
- Characters per token: 4.2, an assumption. It moves every B and C figure in
  proportion.
- Four passes over TinyStories are counted as four times the text, which is
  generous: the source says nearly as good, not equal.

Treat ladder A as right within a factor of three, and B and C as orders of
magnitude.

## Sources

1. Takahashi and Tanaka-Ishii, entropy of English with neural models: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7512401>; Shannon's range and a 2019 replication: <https://pmc.ncbi.nlm.nih.gov/articles/PMC7514546>
2. Besiroglu et al., Chinchilla replication: <https://arxiv.org/abs/2404.10102>
3. Pearce and Song, corrected coefficients: <https://arxiv.org/abs/2406.12907>
4. Muennighoff et al., data-constrained scaling: <https://arxiv.org/abs/2305.16264>
5. Byte Latent Transformer: <https://arxiv.org/abs/2412.09871>
6. The Efficiency Gap in Byte Modeling: <https://arxiv.org/abs/2605.12928>
7. nanochat: <https://github.com/karpathy/nanochat>
8. The Common Pile v0.1: <https://arxiv.org/abs/2506.05209>; FineWeb: <https://arxiv.org/abs/2406.17557>
9. H100 listings, 2026: <https://www.cloudzero.com/blog/h100-gpu-cost/>, <https://www.spheron.network/blog/gpu-cloud-pricing-comparison-2026/>
10. TinyStories: <https://arxiv.org/abs/2305.07759>; file sizes from <https://huggingface.co/datasets/roneneldan/TinyStories>

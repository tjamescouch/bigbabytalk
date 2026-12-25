# `experiments/` — Metal Sweeps, Live Training, and Provenance

Harnesses for the empirical studies in **[`results/`](../results/README.md)**
and [`README.md`](../README.md). Detailed 3-seed ablation tables live in
[`results/prototyping/`](../results/prototyping/README.md); turn-by-turn greedy
LZ77 verbatim factorizations and license audits live in
[`results/plays/`](../results/plays/README.md),
[`results/oasst2/`](../results/oasst2/README.md), and
[`results/epochs/`](../results/epochs/README.md).

| Script | Purpose |
| --- | --- |
| [`ablate_sel.py`](ablate_sel.py) | AST-level structural `.sel` ablations via [`sel_mutator.py`](../sel_mutator.py) across [`src/models/*.sel`](../src/models/) (`--mode sites`, `singles`, `ladder`, `drop-term`, `drop-stage`, `unrepeat`, `bypass`, `drop-constraint`, `perturb`, `--validate`, `--emit-dir`) |
| [`sweep_sel2metal.py`](sweep_sel2metal.py) | Deterministic `sel2metal` Apple Silicon GPU ablations across 12 `.sel` schedule and architecture edits (`--suite quick` / `all`, `--model bpe` / `char`, `--seeds 0,1,2`, `--verify-numpy`) |
| [`plot_prototyping.py`](plot_prototyping.py) | Re-renders [`results/prototyping/prototyping.png`](../results/prototyping/prototyping.png) from `artifacts/sweeps/` receipts |
| [`train_and_chat.py`](train_and_chat.py) | Wall-clock WSD-3 trainer and KV-cached streaming REPL for `r2_08` (`ALiBi + RMSNorm + SwiGLU`), scaling from `165K` (`tiny`) up to `70.04M` (`max`) on Metal |
| [`fetch_tinystories.py`](fetch_tinystories.py) | Downloads and constant-RAM-shards TinyStories (`--max-mb 400`, `--full`) or dialogue corpora labeled human-authored by their dataset cards (`--corpus plays`, `--corpus oasst2`, `--corpus simplewiki`) into `~/.cache/sel` and `artifacts/` |
| [`trace_provenance.py`](trace_provenance.py) | Computes exact greedy LZ77 verbatim factors and per-character training-set spans, rendering the curve and splice-map figures in [`results/epochs/`](../results/epochs/README.md), [`results/oasst2/`](../results/oasst2/README.md), and [`results/plays/`](../results/plays/README.md) |
| [`run_ladder_a2.py`](run_ladder_a2.py) | Resumable single-pass `2.20B`-character Ladder A Rung `A2` size-sweep runner (`A2_1M4`..`A2_80M` directly from `bigbabytalk.rungs.LADDER_A` at `L = A1_SELECTED_CONTEXT_L = 128`, with optional `--context` for explicit context ablations) |
| [`run_ladder_a3_a4.py`](run_ladder_a3_a4.py) | Resumable 4-pass (`8.80B`-character) Ladder A Rungs `A3_40M` (`N* = 40M` knee, `44.63M` weights) & `A4_80M` (`2 N* = 80M`, `84.29M` weights) ceiling runner at `L = 128` ([`docs/PREDICTIONS.md` §4](../docs/PREDICTIONS.md)) |
| [`eval_dream_step0.py`](eval_dream_step0.py) | Pre-registered Dream-phase Step 0 CPU benchmark ([`docs/DREAM.md`](../docs/DREAM.md), [`docs/PREDICTIONS.md` §3](../docs/PREDICTIONS.md)) measuring behavioral and external-reference in-context correction gaps across `4.20M` and `70.04M` checkpoints |
| [`plot_results_gallery.py`](plot_results_gallery.py) | Renders [`results/ladder/a2_prelim.png`](../results/ladder/a2_prelim.png), [`results/ladder/a3_prelim.png`](../results/ladder/a3_prelim.png), [`results/grpo/grpo.png`](../results/grpo/grpo.png), [`results/grpo/grpo_control.png`](../results/grpo/grpo_control.png), [`results/grpo/dream_step0.png`](../results/grpo/dream_step0.png), [`results/epochs/blind50_control.png`](../results/epochs/blind50_control.png), and [`results/silicon/silicon.png`](../results/silicon/silicon.png) |

## 1. `sweep_sel2metal.py`: 4-second `.sel` GPU ablations

Compiles each `.sel` variant to Metal (`metal-f32` or `metal-df64`), runs
device-resident Adam/WSD on GPU, and verifies every solved checkpoint against
an independent `float64` NumPy forward pass:

```sh
python3 experiments/sweep_sel2metal.py --suite quick --verify-numpy
python3 experiments/sweep_sel2metal.py --suite all --seeds 0,1,2 --verify-numpy
python3 experiments/sweep_sel2metal.py --model char --only r2_01,r2_03,r2_06,r2_08 --seeds 0,1,2 --verify-numpy
python3 experiments/plot_prototyping.py
```

## 2. `train_and_chat.py`: prose completion vs. human dialogue REPL

`train_and_chat.py` matches its final 20% cooldown and REPL framing to the
corpus:

- **Raw prose** (`valid`, `train`, `full` TinyStories, or plain-text `--input`):
  100% raw pretraining (`Prompt >` story completion REPL; zero synthetic chat
  wrappers).
- **Dialogue corpora** (`plays` / `standard_ebooks`, `oasst2`, `simplewiki`, or `--input` with
  `User:` / `Baby:` turns): final-20% `P2-chat-sft` cooldown on `User:` / `Baby:` turns
  and `You >` / `Baby >` chat REPL, with optional continual Predictive-Sentiment
  GRPO (`--continual-rl`, [`src/models/grpo.sel`](../src/models/grpo.sel); mechanism only).

| Command | Corpus | Source & license (cached locally, never in git) | Default REPL & checkpoint |
| --- | ---: | --- | --- |
| `python3 experiments/train_and_chat.py --minutes 60` | `22.5 MB` | `TinyStoriesV2-GPT4-valid` (`CDLA-Sharing-1.0`) | `Prompt >` (`checkpoints/chat_r2_08`) |
| `python3 experiments/train_and_chat.py --corpus train --max-mb 400 --minutes 60` | `400 MB` | `TinyStoriesV2-GPT4-train` slice (`CDLA-Sharing-1.0`) | `Prompt >` (`checkpoints/chat_r2_08_train`) |
| `python3 experiments/train_and_chat.py --corpus full --minutes 60` | `2.23 GB` | `TinyStoriesV2-GPT4-train` full (`CDLA-Sharing-1.0`) | `Prompt >` (`checkpoints/chat_r2_08_train`) |
| `python3 experiments/train_and_chat.py --corpus plays --preset large --minutes 20` | `18.5 MB` | 116 CC0-verified `Standard Ebooks` Drama plays (`CC0-1.0` + pre-1929 US Public Domain) | `You >` / `Baby >` (`checkpoints/chat_r2_08_standard_ebooks`) |
| `python3 experiments/train_and_chat.py --corpus oasst2 --preset large --minutes 12` | `54.4 MB` | `OpenAssistant/oasst2` (`Apache-2.0`; card-labeled human crowdworker trees) | `You >` / `Baby >` (`checkpoints/chat_r2_08_oasst2`) |
| `python3 experiments/train_and_chat.py --corpus simplewiki --preset max --minutes 120` | `~430 MB` | `SimpleWiki` (`CC-BY-SA-4.0`) + `oasst2` + `Dolly-15k` (`CC-BY-SA-3.0`) | `You >` / `Baby >` (`checkpoints/chat_r2_08_simplewiki_max`) |

Pressing `Ctrl+C` during training commits the latest device-resident chunk and
drops straight into the streaming KV-cached REPL (`/trace`, `/raw`, `/chat`,
`/rl`, `/predict`, `/good`, `/bad`, `/temp`, `/top_p`, `/rep`, `/tokens`,
`/reset`, `/quit`).

```sh
python3 experiments/train_and_chat.py --corpus plays --preset large --minutes 4 --continual-rl
python3 experiments/train_and_chat.py --chat-only --ckpt checkpoints/chat_r2_08_oasst2 --continual-rl --rl-group-size 6
```

## 3. `trace_provenance.py` & `plot_results_gallery.py`

```sh
python3 experiments/trace_provenance.py
python3 experiments/trace_provenance.py --plays-only
python3 experiments/trace_provenance.py --oasst2-only
python3 experiments/plot_results_gallery.py --all
```

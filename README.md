# bigbabytalk

Code-complete Ladder A architecture and verification harness for scaling
[babytalk](https://github.com/tjamescouch/babytalk) to the entropy ceiling of
[TinyStories](https://arxiv.org/abs/2305.07759) (implementing
[`docs/PLAN.md`](docs/PLAN.md)).

## Design principles (from `docs/PLAN.md`)

1. **One readable page of Selection Calculus across every rung (`src/big.sel`):**
   From the 115k-parameter `tiny` CI smoke rung through `A0` (1.4M), `A1`
   (`L = 128..1024`), `A2` (1.4M → 80M), `A3` (4 passes), and `A4` (156M ceiling
   check), the model is the exact same 18-line `.sel` file using `(block(...) ** NL)`.
   Hardware, `bfloat16` mixed precision, multi-GPU sharding, and checkpoints
   stay strictly in the runner/sidecars—`net` never mentions a GPU.
2. **Strided-tail context evaluation (`tail_loss`):**
   Alongside full-window `loss` (kept for Rung `A0` parity with `sel`'s
   `stories.sel`), `src/big.sel` defines:
   ```sel
   tail_loss = E[(x, y) ~ Dte] +[i: L2..L-1] xent(net(x)[i], y[i]) / (L - L2)
   ```
   Paired with `L/2`-strided evaluation windows, every scored character has at
   least `L/2` characters of context—preventing short-prefix dilution during
   Rung `A1`'s `128..1024` context sweep.
3. **Closes the Ladder A runtime gaps without taxing `src/big.sel`:**
   - **Save & resume:** Atomic `.tmp` → `os.replace` checkpoints (`checkpoint.py`)
     preserving weights, AdamW first/second moments (`m`, `v`), global `step`
     (with `schedule_steps` decoupled from `--max-steps` so cosine LR decay and
     64-bit minibatch RNG keys continue seamlessly across restarts), and SHA-256
     weight verification.
   - **Corpora past `2^31` characters:** Tokenized streams live on disk as
     `uint8` memory-mapped shards (`train.u8.bin`, ~2.2 GB for all of TinyStories
     instead of ~9 GB in `int32`) with 64-bit batch gather (`sample_batch_64`).
   - **Mixed precision, AdamW, grad clipping & multi-GPU (`engine.py`):**
     `--backend jax` runs `src/big.sel`'s exact parameter dictionary under
     `jax.jit` (and `jax.pmap` across multiple GPUs) with `bfloat16` compute,
     `float32` master weights + LayerNorm/softmax reductions, decoupled AdamW
     (2D+ weights decayed, biases and `posenc0.P` undecayed), and global L2
     clipping. `--backend sel` runs `src/big.sel` directly in `sel.Program`, and
     `bigbabytalk bench` enforces the **No hidden tax** parity check.
   - **Zero validation leakage (`data/babytalk_297_sha256.txt`):**
     Ships the frozen SHA-256 hashes of `babytalk`'s 297 validation stories so
     `prepare` strips them from TinyStories before sharding.
   - **Every check in `docs/PLAN.md`:** Independent float64 NumPy forward &
     backward referee (`reference.py`), chunked 1/2/3/4-gram baselines, exact
     longest-common-substring anti-parrot auditor (`memorization.py`), frozen 50
     blind prompts + anonymized eval sheet generator (`prompts/blind_50.txt`),
     empirical power-law entropy-floor fitter (`scaling.py`), and a 1-page
     distillation program (`src/taught.sel`) to teach `babytalk`'s 34k-weight
     `talk_lm.v` silicon chip.

## Quickstart

```sh
pip install -e ".[train,test]"

# 1. Inspect the pre-registered Ladder A table (params, FLOPs, H100 cost, predicted bpc)
python -m bigbabytalk plan

# 2. Run the offline unit + differential test suite
python -m unittest discover -s tests -v

# 3. Run the end-to-end miniature Ladder A simulation (leak filter, crash-resume,
#    NumPy parity, n-grams, anti-parrot LCS, scaling fit, and figures)
python -m bigbabytalk simulate-ladder --out artifacts/sim

# 4. Prepare full TinyStories shards (drops babytalk's 297 stories automatically)
python -m bigbabytalk prepare --input /path/to/TinyStoriesV2-GPT4-train.txt --out artifacts/tinystories

# 5. Train or auto-resume Rung A0 -> A4
python -m bigbabytalk train --rung A0 --shards artifacts/tinystories --ckpt checkpoints/A0
python -m bigbabytalk verify --ckpt checkpoints/A0 --shards artifacts/tinystories

# 6. Reproduce the local TinyStories-297 empirical smoke receipt & figures
python -m bigbabytalk local-receipt --steps 850 --schedule-steps 850 --batch 24 --lr 0.008
```

## Verified local empirical receipt (`tiny` rung on TinyStories-297 90/10 split)

Before burning GPU hours on Rungs `A0`–`A4`, `python -m bigbabytalk local-receipt`
verifies the entire stack end-to-end on the exact 90/10 contiguous character
split of `babytalk/corpus.txt` (`229,854` training characters, `25,555` held-out
characters, `V = 65`, zero train/test character overlap, plus automated verification
that `data/babytalk_297_sha256.txt` filters all `297/297` stories when preparing
external TinyStories shards) using the float64 analytical NumPy BLAS engine with
mid-run checkpoint crash/resume (`step 425 -> 850`):

![bigbabytalk tiny empirical receipt](figures/smoke_progress.png)

| Model / yardstick | Parameters | Context `L` | Held-out full (`nats/char`) | Held-out strided tail (`nats/char`) | Bits/char (`tail`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1-gram smoothed counts (`mumble`) | 65 | 1 | 3.0435 | 3.0435 | 4.3908 |
| 2-gram smoothed counts (`parrot`) | 4,225 | 1 | 2.2824 | 2.2824 | 3.2928 |
| 3-gram smoothed counts | — | 2 | 1.6645 | 1.6645 | 2.4014 |
| `babytalk` 1-layer post-norm `talk` | 34,112 | 16 | 1.4970 | — | — |
| 4-gram smoothed counts | — | 3 | 1.3529 | 1.3529 | 1.9518 |
| **`bigbabytalk` 2-layer pre-norm `tiny` (`src/big.sel`)** | **111,360** | **64** | **1.3738** | **1.3369** | **1.9288** |

- **Checkpoint SHA-256 receipt (`step 850`, `1,305,600` chars read):**
  `c009bd7a7a4f5cdba5db3f1783d201e6a0c937f8c9cd32fedf387faa52b19361`
- **Anti-parrot longest-common-substring audit (4 prompts × 200 generated chars vs. training shard):**
  longest verbatim run = `41` chars (`< 48` parrot threshold), novel 16-grams = `94.9%`, `any_parrot = false`.

## Pre-registered Ladder A scaling plan ($V = 96$, full 2.2 GB TinyStories)

![Ladder A scaling curve](figures/ladder_a_plan.png)

# bigbabytalk

Code-complete Ladder A architecture and verification harness for scaling
`babytalk` to the entropy ceiling of [TinyStories](https://arxiv.org/abs/2305.07759)
(implementing [`../docs/PLAN.md`](../docs/PLAN.md)).

Currently co-located inside `babytalk/bigbabytalk/` with zero parent-package
imports so it can be split into its own repository in one command whenever ready.

## Design principles (from `PLAN.md`)

1. **One readable page of Selection Calculus across every rung (`src/big.sel`):**
   From the 108k-parameter `tiny` CI smoke rung through `A0` (1.4M), `A1`
   (`L = 128..1024`), `A2` (1.4M → 80M), `A3` (4 passes), and `A4` (161M ceiling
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
     (so cosine LR decay and 64-bit minibatch RNG keys continue seamlessly), and
     SHA-256 weight verification.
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
     `freeze-exclusions` hashes `babytalk`'s 297 stories so `prepare` strips
     them from TinyStories before sharding—even after repo migration.
   - **Every check in `PLAN.md`:** Independent float64 NumPy forward & backward
     referee (`reference.py`), chunked 1/2/3/4-gram baselines, exact longest-common-substring
     anti-parrot auditor (`memorization.py`), frozen 50 blind prompts + anonymized
     eval sheet generator (`prompts/blind_50.txt`), empirical power-law entropy-floor
     fitter (`scaling.py`), and a 1-page distillation program (`src/taught.sel`)
     to teach `babytalk`'s 34k-weight `talk_lm.v` silicon chip.

## Quickstart

```sh
cd bigbabytalk
pip install -e ".[train,test]"

# 1. Inspect the pre-registered Ladder A table (params, FLOPs, H100 cost, predicted bpc)
python -m bigbabytalk plan

# 2. Run the offline unit + differential test suite
python -m unittest discover -s tests -v

# 3. Run the end-to-end miniature Ladder A simulation (leak filter, crash-resume,
#    NumPy parity, n-grams, anti-parrot LCS, scaling fit, and figures)
python -m bigbabytalk simulate-ladder --out artifacts/sim

# 4. Prepare full TinyStories shards (drops babytalk's 297 stories automatically)
python -m bigbabytalk freeze-exclusions
python -m bigbabytalk prepare --input /path/to/TinyStoriesV2-GPT4-train.txt --out artifacts/tinystories

# 5. Train or auto-resume Rung A0 -> A4
python -m bigbabytalk train --rung A0 --shards artifacts/tinystories --ckpt checkpoints/A0
python -m bigbabytalk verify --ckpt checkpoints/A0 --shards artifacts/tinystories
```

## Migrating `bigbabytalk` to its own repository later

Because `bigbabytalk/` has its own `pyproject.toml`, `.gitignore`, tests, frozen
50 prompts, and frozen 297-story SHA-256 exclusion list (`data/babytalk_297_sha256.txt`),
splitting it out with full Git history preserved is two commands from the
`babytalk` root:

```sh
python -m bigbabytalk freeze-exclusions
git subtree split --prefix=bigbabytalk -b bigbabytalk-main
```

Push `bigbabytalk-main` to `main` of the new repository, then `git rm -r bigbabytalk`
here whenever you're ready.

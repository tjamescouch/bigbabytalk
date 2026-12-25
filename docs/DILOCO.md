# DiLoCo Across the `sel2metal` Backends — Phase 0 Lock & Reference Audit

This document freezes the **Phase 0** decisions, cryptographic holdout hashes, reference-implementation checks, and phase gates for running **DiLoCo** ([Douillard et al., 2023](https://arxiv.org/abs/2311.08105); [OpenDiLoCo, Jaghouar et al., 2024](https://arxiv.org/abs/2407.07852)) across mixed `sel2metal` hardware backends (`metal-f32` / `metal-df64` on Apple Silicon, `cuda-f32` / `cuda-tc` / `cuda-f64` on NVIDIA CUDA, and `cpu` `float64` on the hub).

The machine-checked lock receipt lives in [`configs/diloco_lock.json`](../configs/diloco_lock.json).

---

## 1. Settled Phase 0 Decisions (`2026-12-24`)

1. **Pure-SEL outer Nesterov step on `cpu` (`float64`):** Written in [`src/models/diloco.sel`](../src/models/diloco.sel) and executed on `--backend cpu` in IEEE-754 `float64`, preserving `bigbabytalk`'s invariant that `src/` contains **only** pure `.sel` files while `SelMutator` can formally ablate the outer optimizer (`D2-avg` no-momentum $\mu = 0, \eta = 1$, Heavy-Ball vs. Nesterov lookahead, and outer learning-rate perturbations).
2. **No single-worker pretraining warmup before DiLoCo (`pretrain_steps = 0`):** Workers fork at step `0` (long-term design note: pretrain/warmup staging belongs declaratively in the `.sel` `via` tail syntax rather than ad-hoc Python wrapper logic).
3. **Phase 2 transport:** A local shared hub directory on the Mac Studio synced to and from the Colab worker via a headless `google-colab-cli` pull/push worker daemon (outbound-only from Colab's perspective, zero public ports or hosting, no interactive Google Drive browser OAuth prompt, survives dropped Colab VM sessions).
4. **Second worker GPU selection (`Colab`):** Request `A100` or `L4` first (and `H100` without `--high-mem` when available on the Ultra pool), falling back to `T4` only when HTTP `503` capacity exhaustion persists.
5. **Mac Studio upload bandwidth (`< 20 Mbit/s`) & $H$ / wire-precision rule:** At `< 20 Mbit/s`, uploading `337 MB` (`float32` `A2_80M` weights) takes `> 135 s` (`> 39%` of a `344 s` `H = 250` Mac training round). Per the plan's gate rule, Phase 1 sweeps `H in {50, 100, 250, 500}` on `A2_1M4`, and Phase 2 measures actual round-1 link throughput before locking whether `D2-mixed` runs at `H = 250`, raises `H` (`500`), or activates `float16` wire payloads early—stopping to ask James if any locked setting needs to move to meet the `< 10%` overhead gate.
6. **Sweeps & quality margin:** Cheap sweeps (`H`, pretrain fraction) run on **`A2_1M4`** (`2,927,424` weights); headline arms run on **`A2_80M`** (`84,288,768` weights) with locked quality margin **`|D2-mixed - B2| <= 0.006` nats/char** (`>= 3` seeds each for `B2` and `D2-mixed`).

---

## 2. Phase 0 Reference Audit (Items Unchecked When Drafting the Plan)

1. **OpenDiLoCo 180-line PyTorch reference & exact Nesterov equation:**
   OpenDiLoCo defines `outer_optimizer = torch.optim.SGD(params, lr=0.7, momentum=0.9, nesterov=True)` (`dampening = 0`). At every sync boundary ($H$ inner steps), each worker reports $\Delta_i^{(t)} = \theta^{(t)} - \theta_i^{(t, H)}$, `param.grad` is set to $\bar{\Delta}^{(t)} = \sum_i w_i \Delta_i^{(t)}$ ($\sum_i w_i = 1$), `param.data` is restored to $\theta^{(t)}$, and `outer_optimizer.step()` computes:
   ```math
   v^{(t+1)} = \mu\,v^{(t)} + \bar{\Delta}^{(t)}, \qquad \theta^{(t+1)} = \theta^{(t)} - \eta\left(\mu\,v^{(t+1)} + \bar{\Delta}^{(t)}\right)
   ```
   When $K = 1, \eta = 1.0, \mu = 0.0$ (`B1`), $\theta^{(t+1)} = \theta^{(t)} - (\theta^{(t)} - \theta_1^{(t,H)}) = \theta_1^{(t,H)}$ identically.
2. **Inner AdamW state persistence across rounds:**
   Confirmed in both Douillard et al. (`2311.08105`) and OpenDiLoCo (`2407.07852`): each worker **retains** its running AdamW first/second moments (`m`, `v`) and global step counter `step` across outer sync rounds without resetting and without transmitting `m, v`. [`bigbabytalk/engine.py`](../bigbabytalk/engine.py) (`opt_m`, `opt_v`, `opt_step`, `opt_horizon_steps`) and `sel2metal` already preserve IEEE-754 `float64` AdamW state across chunked calls.
3. **`B1 == B0` host-master precision note:**
   In `bigbabytalk/engine.py`, `sel2metal` preserves bit-exact continuity across chunks by passing `float64` master weights between chunks. When `B1` passes `float64` weights/deltas locally (`wire_dtype="float64"`), `B1` reproduces unchunked `B0` to `< 1e-12` (bit-exact on CPU/Metal chunked). When `B1` quantizes weights and deltas to `float32` on the wire every $H$ steps (`wire_dtype="float32"`), each sync boundary rounds master weights to `float32`—matching a `float32`-checkpointed `B0` at identical $H$-step boundaries to `1.2e-7` and staying well inside `0.006` nats/char over full training. Both checks are enforced in Phase 1.
4. **Equal-token step horizon (`34,058 / K`):**
   One pass of `A2_80M` (`2.20B` chars) equals `34,058` steps at `batch = 128`. At equal total tokens, `B2` (`1` worker at `batch = 256`) and `D2-*` (`K = 2` workers at `batch = 128` each) execute **`17,029` inner steps per worker** (`opt_horizon_steps = 34,058 // K`, `warmup_steps = 2,000 // K`).
5. **Unequal step counts & FedNova normalization:**
   Per Wang et al. (*FedNova*, NeurIPS 2020), when heterogeneous workers run unequal step counts $H_i$, weighting $\Delta_i$ by tokens processed ($\propto H_i$) biases the stationary objective toward the fast worker because $\|\Delta_i\|$ already scales with $H_i$. Correct unequal-step aggregation normalizes each displacement by $H_i$ first: $\bar{\Delta}_{\text{FedNova}} = \tau_{\text{eff}} \sum_i p_i (\Delta_i / H_i)$. Phases 1–2 keep fixed $H$ across workers so $w_i = 1/K$ is exact and unbiased.
6. **Bit-identical `cpu` `float64` outer step across OS/BLAS builds:**
   Unlike matrix multiplications (`cblas_dgemm`), elementwise IEEE-754 `float64` `*`, `+`, `-` in `src/models/diloco.sel` on `--backend cpu` performs zero threaded reductions on `theta_next` and `vel_next`, making the hub outer step deterministic across macOS Accelerate and Linux portable builds.

---

## 3. Locked Holdout Cryptographic Receipt (`artifacts/ts_bpe_full`)

- `hold.u16.bin` (`133,251` `uint16` tokens): `63bb227010e3a1f93ed532ac8c317a7160cbf9ad14b249884a9ddf2e32bbf0b9`
- `hold.chars.u8.bin`: `7b6270ca3904a9bd3ff1b9fa2d0fda024f8608abb3daaaedc623740092bdd6b8`
- `bpe.json` (`V = 4,096`): `98f2e9429c68d077fdfa3ad772e051bdbc4d6e2ee288abe8cef07b60092e9bdc`
- `corpus.meta.json`: `f6f5d226cad0e76376bca3d6cc3616ca7d6030aaf8e0d17ea89ebe9328f28616`
- Strided `L = 128, stride = 64` `(Xte, Yte)` (`2,081` windows, `<i4`): `1484f467ad2be738dfaa855324bdc31f10d53c1a07e0ab48647c0da97fada985`
- `Clen[4096]` (`<f8` token character lengths): `704a699bbdae0b9ffd217cff88ae6c1e059bdd04e569910da55c6e797c9f55c1`

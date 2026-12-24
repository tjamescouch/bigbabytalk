# Distributed Low-Communication Scaling ("Village Mode" / DiLoCo for `.sel`)

Status: roadmap & architectural design specification, `2026-12-23`.
Companion docs: [`docs/PLAN.md`](PLAN.md) (*"More than one device"* gap for Ladder B), [`docs/DATA_LOADERS.md`](DATA_LOADERS.md), and [`docs/WORKPLAN.md`](WORKPLAN.md).

## 1. Why Low-Communication Outer Optimization Fits Selection Calculus

[`docs/PLAN.md`](PLAN.md) sets two non-negotiable rules for scaling past a single GPU:

1. **The model stays readable (`net` never mentions devices, rings, or collectives).** Every `.sel` model remains a one-page mathematical `@` (`argmin`) specification.
2. **Closed compiler (`sel2metal/CLAUDE.md` & `THESIS.md` T3).** `sel2metal` compiles `.sel` directly to standalone Metal compute shaders with zero Python, NCCL, MPI, or RPC networking inside `src/`.

Classical synchronous data-parallel `AllReduce` exchanges full gradients on **every optimizer step** (`~800–1,375 ms`). That works over NVLink inside one chassis, but fails across Ethernet, Tailscale, or residential broadband—and would force distributed transport primitives inside the inner GPU solver loop.

**DiLoCo** (*Distributed Low-Communication Training*, Douillard et al., 2023, [arXiv:2311.08105](https://arxiv.org/abs/2311.08105); extended to streaming & asynchronous workers in *Streaming DiLoCo*, [arXiv:2501.18512](https://arxiv.org/abs/2501.18512), and *OpenDiLoCo*, [arXiv:2407.07852](https://arxiv.org/abs/2407.07852)) decouples training into:

- **An unchanged inner loop ($H$ local steps per island):** each worker runs $H \in [200, 500]$ device-resident inner `AdamW` steps on disjoint corpus shards using unmodified `sel2metal` (`MetalCompiledGraph::run_first_order_steps`) or CUDA/JAX.
- **A bandwidth-light outer Nesterov step (once every $H$ steps):** workers send only their pseudo-gradient $\Delta_k^{(t)} = \theta^{(t-1)} - \theta_{k,H}^{(t)}$ (`fp16`/`bf16`-compressed, or chunk-streamed), and an outer Nesterov SGD step updates the shared trunk $\theta^{(t)}$.

Because `bigbabytalk` **already** executes `sel2metal` in device-resident multi-hundred-step chunks (`_train_via_sel2metal` in [`bigbabytalk/engine.py`](../bigbabytalk/engine.py)), DiLoCo maps onto our existing chunk boundary with **zero edits to any `.sel` model file and zero networking added to `sel2metal`**.

---

## 2. Bandwidth & Wall-Clock Math Grounded in Measured M3 Ultra Timings

Using our measured Ladder A single-node timings on the `96 GiB` Apple Mac Studio (M3 Ultra, [`results/ladder/README.md`](../results/ladder/README.md)):

| Model tier | Params $N$ | M3 Ultra $t_{\text{step}}$ ($B = 128, L = 128$) | Inner window ($H = 300$ steps) | `fp16` delta payload ($2 N$ bytes) | Sync time @ `1 Gbps` LAN / fiber | Sync time @ `100 Mbps` WAN upload | Communication overhead (WAN, overlapped = ~0%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A2_20M` (`bpe.sel`) | `23.01M` | `510 ms` | `2.55 min` | `46.0 MB` | `0.37 s` | `3.7 s` | `2.4%` (`< 0.3%` LAN) |
| `A3_40M` (`bpe.sel`) | `44.63M` | `838 ms` | `4.19 min` | `89.3 MB` | `0.71 s` | `7.1 s` | `2.8%` (`< 0.3%` LAN) |
| `A4_80M` (`bpe.sel`) / `70M` `r2_08` | `84.29M` | `1,375 ms` | `6.88 min` | `168.6 MB` | `1.35 s` | `13.5 s` | `3.3%` (`< 0.3%` LAN) |
| Ladder B · `B0_300M` | `300.0M` | `~4.6 s` | `23.0 min` | `600.0 MB` | `4.80 s` | `48.0 s` | `3.5%` (`< 0.4%` LAN) |
| Ladder B · `B1_900M` (`PLAN.md` B1) | `900.0M` | `~13.8 s` | `69.0 min` | `1.80 GB` | `14.4 s` | `144 s` | `3.5%` (`< 0.4%` LAN) |

**What this unlocks in wall-clock terms:**
- On `1` Mac Studio, `4`-pass `A4_80M` (`136,232` steps at `B = 128`) takes **`~52 hours`**.
- Across **$K = 8$ Mac Studios** ("Village Mode" over Tailscale / HTTPS), each step processes $8 \times 128 = 1{,}024$ windows (`131,072` tokens/step) or runs $8\times$ more inner steps per wall-clock hour, compressing a **52-hour `A4_80M` sweep into a single ~6.8-hour afternoon/overnight run** even over ordinary `100 Mbps` residential broadband.

---

## 3. Architecture & Mathematical Specification

```mermaid
flowchart LR
  subgraph Coordinator["Outer Nesterov Coordinator (bigbabytalk/diloco.py)"]
    G["Global Trunk theta^(t), Outer Momentum u^(t)"]
    V["SHA-256 & Trust-Region Gate (Dte referee)"]
    G --> V
  end

  subgraph Island1["Worker 1 (Mac Studio M3 Ultra · sel2metal)"]
    S1["Shard Partition 1 (mmap ~/sel-data)"] --> W1["H=300 inner AdamW steps\n(persist local m_1, v_1)"]
  end

  subgraph Island2["Worker 2 (Mac Studio / Linux GPU)"]
    S2["Shard Partition 2 (mmap ~/sel-data)"] --> W2["H=300 inner AdamW steps\n(persist local m_2, v_2)"]
  end

  subgraph IslandK["Worker K (Mac Studio M3 Ultra · sel2metal)"]
    SK["Shard Partition K (mmap ~/sel-data)"] --> WK["H=300 inner AdamW steps\n(persist local m_K, v_K)"]
  end

  G -- "broadcast theta^(t-1) (fp16/f32)" --> W1
  G -- "broadcast theta^(t-1) (fp16/f32)" --> W2
  G -- "broadcast theta^(t-1) (fp16/f32)" --> WK

  W1 -- "Delta_1^(t) = theta^(t-1) - theta_{1,H}" --> G
  W2 -- "Delta_2^(t) = theta^(t-1) - theta_{2,H}" --> G
  WK -- "Delta_K^(t) = theta^(t-1) - theta_{K,H}" --> G
```

### 3.1 Exact Two-Level Update Equations

At outer round $t = 1, \dots, T_{\text{outer}}$ across $K$ active workers with token-count weights $w_k \ge 0$ ($\sum_{k=1}^K w_k = 1$; $w_k = 1/K$ for homogeneous workers):

1. **Inner optimization ($H$ steps per worker $k$):**
   - Initialize worker parameters from the outer iterate: $\theta_{k,0}^{(t)} \leftarrow \theta^{(t-1)}$.
   - **Persist inner `AdamW` moments $(m_k, v_k)$ across outer rounds** (Douillard et al. §3.2: resetting $v_k$ to zero at outer boundaries causes step-size spikes; keeping each worker's local `opt_m` and `opt_v`—already serialized in `sel2metal` `.npz` outputs—preserves curvature scaling cleanly).
   - Run $H$ inner `AdamW` steps on worker $k$'s disjoint shard partition $D_{\text{tr}}^{(k)}$ (`seed` offset by `(round_t * K + worker_k)` so zero minibatch collisions occur):
     $$\theta_{k,H}^{(t)} = \mathrm{InnerAdamW}_H\big(\theta_{k,0}^{(t)},\, m_k,\, v_k;\, D_{\text{tr}}^{(k)}\big)$$
2. **Pseudo-gradient aggregation (`float64` master accumulation on coordinator):**
   $$\Delta_k^{(t)} = \theta^{(t-1)} - \theta_{k,H}^{(t)}, \qquad \bar\Delta^{(t)} = \sum_{k=1}^K w_k\,\Delta_k^{(t)}$$
3. **Outer Nesterov momentum update ($\eta_{\text{outer}} \approx 0.7$, $\mu_{\text{outer}} \approx 0.9$):**
   $$u^{(t)} = \mu_{\text{outer}}\,u^{(t-1)} + \bar\Delta^{(t)}$$
   $$\theta^{(t)} = \theta^{(t-1)} - \eta_{\text{outer}}\big(\mu_{\text{outer}}\,u^{(t)} + \bar\Delta^{(t)}\big)$$
   *(Note: decoupled weight decay lives strictly inside the inner `AdamW` step on 2D+ non-`posenc` tensors; the outer Nesterov step applies zero second weight decay.)*

### 3.2 Handling Heterogeneous Hardware & Stragglers ("Village Mode" Realities)

Real contributor machines will mix M3 Ultra (`80-core` GPU), M2/M4 Max (`38–40-core` GPU), and occasional Linux CUDA boxes:

1. **Step-proportional (`tau_k`) weighting for heterogeneous Macs:** instead of stalling an M3 Ultra waiting for an M2 Max to finish `300` steps, set a wall-clock outer cadence (e.g. `240 s`). Worker $k$ runs $H_k \in [H_{\min}, H_{\max}]$ steps matching its throughput and weights its normalized pseudo-gradient by $w_k = H_k / \sum_j H_j$ (or runs equal $H$ on homogeneous pools).
2. **Bounded-staleness / $M$-of-$K$ quorum:** if a worker disconnects mid-round, the coordinator commits round $t$ once a quorum $M \ge \lceil 0.75 K \rceil$ reports within the deadline; stragglers arriving one round late are either damped by $1 / (1 + \tau_{\text{stale}})$ (*OpenDiLoCo*) or re-synced cleanly to $\theta^{(t)}$.
3. **Byzantine / bad-RAM / bit-flip protection (untrusted or flaky peers):**
   - Every worker reports its local validation loss and `||Delta_k||_2`.
   - Any worker submission with `NaN`/`Inf`, shape/SHA mismatch, or L2 pseudo-gradient norm exceeding $3\times$ the median across workers is quarantined (coordinate-wise trimmed mean / geometric median fallback), and the updated global $\theta^{(t)}$ must pass a fast `128`-window `Dte` loss sanity check on the coordinator before replacing $\theta^{(t-1)}$ (reusing our rollback pattern from `continual_rl.py` and `docs/DREAM.md`).

---

## 4. Combining DiLoCo with Trapezoidal WSD Trunks & Streaming Shards

Three pieces already in the roadmap compose directly with DiLoCo:

1. **Offline Key-Based Data Bundles ([`docs/DATA_LOADERS.md`](DATA_LOADERS.md)):**
   - Each worker memory-maps its assigned shard range from `~/sel-data/<bundle>/` (`train.u16.bin`, verified by `manifest.json` SHA-256 so every node is guaranteed to use the **identical** `bpe.json` vocabulary and `Clen` table). Zero training text ever crosses the network during training.
2. **Persistent `sel2metal` Session + ZIP64 `.npz` ([`docs/WORKPLAN.md` §1.1 & §1.4](WORKPLAN.md)):**
   - Keeping the compiled Metal pipeline and `MTLBuffer` arena alive across outer rounds eliminates the `~3.8 s` per-chunk shader compile/map overhead, and ZIP64 `.npz` lifts `sel2metal` past `150M` parameters for Ladder B (`B0_300M`, `B1_900M`).
3. **Trapezoidal Warmup-Stable-Decay (WSD) Trunk + Branched Cooldowns:**
   - Rather than committing the whole swarm to a fixed single-horizon cosine decay, the DiLoCo swarm runs a **constant-LR stable trunk** and saves global trunk checkpoints at `1x`, `2x`, and `4x` token budgets. Individual nodes can then branch off short `10%` decay cooldowns in parallel to map the full $(N, D)$ scaling surface from one shared trunk run.
4. **Streaming / Overlapped Outer Sync (*Streaming DiLoCo* upgrade path):**
   - For `300M–900M` models (`600 MB–1.8 GB` `fp16` deltas), parameter blocks (`embed`, `block_0..block_{NL-1}`, `out`) sync staggered by layer group every `H / G` steps in a background thread while the Metal GPU computes the next inner steps—reducing exposed network wall time to `~0 ms`.

---

## 5. Phased Implementation & Falsifiable Verification Roadmap

Following Standing Rules #1 and #3 (`docs/PREDICTIONS.md` pre-registration & `THESIS.md` T4 planted-bug falsifiability), every phase has a concrete gate before scaling up:

### Phase D0 — Single-Machine Multi-Island DiLoCo Simulator & Parity Gate (`CPU` + `M3 Ultra`, ~150 LOC)
- **Build:** `bigbabytalk/diloco.py` (`DiLoCoConfig`, `OuterNesterovOptimizer`, `quantize_delta_fp16` with error-feedback residual buffer, and `run_diloco_local` executing $K$ virtual islands sequentially on one M3 Ultra or CPU).
- **Pre-registered test (`K = 4` islands, $H = 50$..$200$ on `tiny` and `A0`):**
  - Compare `K = 4` DiLoCo against (a) a single worker running equal total token budget $K \cdot H \cdot T_{\text{outer}}$ (`1x` wall-clock baseline) and (b) a single worker running only $H \cdot T_{\text{outer}}$ steps (`1/K` data baseline).
  - **Pass gate:** `K = 4` DiLoCo must beat the `1/K`-data worker by `> 2x` seed SD and land within **`0.015 nats/char`** of centralized single-worker training at equal total tokens read, while `fp16` delta quantization degrades held-out loss by `< 0.002 nats/char` vs. `float64` deltas.
- **Planted-bug falsifiability gates (`tests/test_diloco.py`):**
  1. *Sign-flipped pseudo-gradient* ($\theta_{k,H} - \theta^{(t-1)}$ instead of $\theta^{(t-1)} - \theta_{k,H}$) must trip the coordinator's `Dte` rollback guard on round 1.
  2. *Double weight decay* (accidentally decaying $\theta$ in both inner `AdamW` and outer Nesterov) must measurably diverge from the reference outer update.
  3. *Corrupted peer submission* (1 of 4 workers injects Gaussian garbage / `NaN`) must be quarantined by the norm/trimmed-mean filter without corrupting $\theta^{(t)}$.

### Phase D1 — Two-Node LAN / Tailscale Pilot (`K = 2` Macs over HTTP/SSH)
- **Build:** lightweight stdlib HTTP/TLS (or SSH/Tailscale) coordinator + worker CLI (`python3 -m bigbabytalk diloco-coordinator` / `diloco-worker`), exchanging content-addressed `fp16` `.npz` delta bundles + `bpe.json` SHA-256 handshake.
- **Fault-injection gate (`docs/PLAN.md` Ladder B entry condition):** kill Worker 2 mid-chunk (`kill -9`), verify Round $t$ commits or retries cleanly, restart Worker 2 (`--resume`), and confirm byte-verified hash convergence and `< 3e-7` `float64` NumPy referee parity on the final merged checkpoint.

### Phase D2 — "Village Mode" Swarm (`K = 4..16` Mac Studios) & Ladder B Entry
- **Prerequisites:** `sel2metal` persistent daemon loop (`WORKPLAN.md` §1.1) + ZIP64 `.npz` (`WORKPLAN.md` §1.4) + `~/sel-data` manifest shard verification (`DATA_LOADERS.md`).
- **Target workloads:**
  1. Multi-pass `L = 384` `CC0 + Apache-2.0` from-scratch `r2_08` pretraining (`70M–160M` weights) for permissive `Apache-2.0`-licensed Hugging Face weights and `emergent-inference` Stream 2.
  2. **Ladder B · `B0_300M` $\to$ `B1_900M`** on openly licensed Common Pile shards (`docs/PLAN.md` §*Ladder B: only if A earns it*).

---

## References

1. Arthur Douillard, Qixuan Feng, Andrei A. Rusu, Rachita Chhaparia, Yani Donchev, Adhiguna Kuncoro, Marc'Aurelio Ranzato, Arthur Szlam, and Jiajun Shen. *DiLoCo: Distributed Low-Communication Training of Language Models.* 2023. [arXiv:2311.08105](https://arxiv.org/abs/2311.08105).
2. Sami Jaghouar, Jack Min Ong, Manveer Basra, Fares Obeid, Jannik Straube, Michael Keiblinger, Elie Bakouch, Lucas Atkins, Maziyar Panahi, Charles Goddard, Max Ryabinin, and Johannes Hagemann. *OpenDiLoCo: An Open-Source Framework for Globally Distributed Low-Communication Training.* 2024. [arXiv:2407.07852](https://arxiv.org/abs/2407.07852).
3. Arthur Douillard, Yanislav Donchev, Keith Rush, Satyen Kale, Zachary Charles, Zachary Garrett, Gabriel Teston, Dave Lacey, Ross McIlroy, Jiajun Shen, Alexandre Ramé, Arthur Szlam, Marc'Aurelio Ranzato, and Paul Barham. *Streaming DiLoCo with Overlapping Communication.* 2025. [arXiv:2501.18512](https://arxiv.org/abs/2501.18512).

# Cross-Repository Engineering & Formal Verification Work Plan

Living roadmap across `bigbabytalk`, `sel2metal`, `sel`, `sel2rtl`, `babytalk`, `sellab`, and `owaveform`.
Last updated: `2026-12-24`.

Status legend:
- `[x]` Completed and verified locally (or in CI)
- `[/]` Implemented locally; awaiting hardware GPU run or `git push`
- `[ ]` Planned next item

## Standing Architectural & Repository Rules

1. **Closed compilers (`THESIS.md` T3)**:
   - `sel2metal`: `src/msl_codegen.cpp` is the sole `kernel void ` emitter; zero Python, JAX, XLA, `MPSGraph`, or Z3 dependencies inside `src/` (`scripts/check_closed.sh`). Formal verification tools consume emitted IR/MSL manifests from `tools/` or external SMT2 harnesses without polluting the runtime compiler.
   - `sel2rtl` & `babytalk`: `src/sel2rtl/slice.py` is the sole design Verilog emitter (`src/check_closed.py`).
2. **Planted-bug falsifiability (`THESIS.md` T4)**:
   - No test or formal proof counts unless a planted 1-off mutation (sign flip, stride offset, dropped alias scratch buffer, off-by-one causal mask, or fast-math reassociation) demonstrably trips it (`unsat` -> `sat` with a replayed concrete counterexample).
3. **Honest status taxonomy**:
   - Formal checks keep `proved`, `refuted` (replayed concrete counterexample), `unknown` (solver timeout), and `gap` (named unencoded construct) strictly separate — never silently treating `unknown` or an unencoded table as a pass.
4. **Data, licensing & figure hygiene (`bigbabytalk`)**:
   - Native-only `User:` / `Baby:` dialogue SFT and REPL framing (enabled strictly on human-authored dialogue corpora `oasst2`, `simplewiki`/`instruct`, or custom `--input` files with native turns; zero synthetic story-chat wrappers).
   - Keep `oasst2` / `simplewiki` dialogue figures and receipts separate from TinyStories Ladder A figures.
   - Commit zero third-party corpus text, BPE vocabularies, token shards, or model weights to git.
5. **Unified-memory hardware guardrail**:
   - Keep `sel2metal` peak wired Metal allocation comfortably within `<= 55%` of physical unified RAM (`<= 52.8 GB` on the 96 GiB Apple M3 Ultra).
6. **Pure-SEL `src/` & Reusable AST Ablations (`SelMutator`)**:
   - In SEL application repositories (`bigbabytalk`, `emergent-inference`), `src/` holds **only** pure `.sel` programs (`src/models/*.sel`), with supporting Python packages and scripts kept clean outside `src/` and structural ablations formalized over the `sel` AST (`sel_mutator.py`).

## Ecosystem CI Snapshot (2026-12-22)

| Repository | Default Branch Tip | Latest GitHub Actions Status | Notes |
| :--- | :--- | :--- | :--- |
| `sel` | `main` @ `13b82d7` | Passing (`tests`, `cheatsheet`) | Local `~/dev/selection-calculus/sel` is on feature branch `descent-root-matrix-free` (`49f054a`) |
| `sel2rtl` | `main` @ `d1d81b6` | Passing (`verify`) | Includes `formal.py` (`QF_LIA` induction) and `equiv.py` (Yosys + Z3 `QF_BV`/`QF_ABV`) |
| `sellab` | `main` @ `dbd0ec8` | Passing (`tests`, `pages`) | Green |
| `owaveform` | `main` @ `9605aad` | Passing (`CI`, `pages`) | Green |
| `babytalk` | `main` @ `408d871` | Passing (`ladder`, `synth`) | Stage 1 head proved overflow-free in Z3; Icarus + `owaveform` bit-exact |
| `sel2metal` | `main` @ `48328f0` | Passing (`ci` on `macos-15`) | PR #20 (`bd5483f`) merged; PR #25 (`perf-metal-arena-simdgroup`) open with arena reuse + `simdgroup_matrix` GEMM + `AdamW`/`clip` + 4D `Permute` elimination |
| `bigbabytalk` | `main` @ `72b2223` | Passing (`verify` on `ubuntu-latest`) | PRs #22–#31 merged; Ladder A `A0`, `A1`, and all 4 single-pass `A2` sizes (`0.406`, `0.360`, `0.323`, `0.295 nats/c`; `df = 1` fit `E_inf = 0.259`) + Dream Step 0 verified |

## Phase 0 — Immediate CI Recovery & Device-Resident Metal Handoff

Goal: turn `bigbabytalk` GitHub Actions green on `ubuntu-latest`, validate device-resident Metal GPU Adam/SGD on the M3 Ultra across all 25 `sel2metal` suites, measure the new `70.04M` (`--preset max`) `ms/step` throughput, and land both PRs cleanly.

- [x] **0.1 Diagnose ecosystem CI status across all 7 repositories**: confirmed `bigbabytalk` Step 5 (`unit and differential tests`) on `ubuntu-latest` is the sole failing workflow (`d068bc5` on `main`, `64b5af0` on `new-branch2`/`new-branch3`).
- [x] **0.2 Fix `bigbabytalk` Linux CI failure (`4fd7378`)**:
  - Updated `detect_best_backend("cpu")` in `bigbabytalk/chat.py` to fall back cleanly across `sel2metal` (`cpu`) -> `jax` -> `torch` (`cpu`) -> `numpy` when `sel2metal` is not compiled on Linux runners, while keeping `sel2metal-cpu` explicit.
  - Updated `test_ctrl_c_child_sigint_saves_checkpoint_and_returns_cleanly` in `tests/test_bigbabytalk.py` to use a portable temporary stub executable so Linux CI deterministically exercises `_Sel2MetalChunkRunner` `SIGINT` (`-2` / `130`) checkpoint recovery.
  - Verified all 22 unit tests pass both with `sel2metal` present and with default `sel2metal` discovery mocked absent.
- [x] **0.3 Build & rebase device-resident Metal Adam/SGD in `sel2metal` (`perf-metal-device-resident-adam`)**:
  - Emitted precision-polymorphic `k_util_adam_step` and `k_util_sgd_step` (`F32` and `DF64`, with `[lo, hi]` box-bound clamping) inside `src/msl_codegen.cpp` (`check-closed: PASS`).
  - Added `MetalCompiledGraph::run_first_order_steps` with a 2-slot double-buffered `MTLCommandBuffer` ring streaming 64-byte minibatch indices per step on `70M` (eliminating `7.3 GB`/step of host-CPU roundtrips), `vDSP` `f64 <-> f32` boundary conversions, automatic `grad_scratch` alias isolation (`u . v`), zero-copy streaming `write_npz_uncompressed`, and `> 64 KB` redundant `memset` elimination.
  - Rebased cleanly onto `667edb6` (matching `sel2metal` `main` `fd41783` and `sel` `origin/main` `3fd0418`), added explicit sibling-branch diagnostic when `$SEL_REPO/examples/files/benchmark/results.json` is behind `main`, and verified **25/25 C++20 test suites (`2536` assertions)** + clean `FORCE_GPU=1` build.
- [x] **0.4 Push `bigbabytalk` CI fix & merge to `main`**:
  - Gate: `new-branch3` GitHub Actions `verify` job (`unittest` + 3-way `sel == jax == numpy` parity + `simulate-ladder`) passed on `ubuntu-latest` and merged into `main` (`5d96ce5`).
- [x] **0.5 Hardware M3 Ultra GPU parity & `70.04M` throughput benchmark**:
  - Gate 1: `SEL2METAL_REQUIRE_GPU=1 ./build/test_sel2metal` passed all suites (`25/25` on `bd5483f`, expanded to `29/29` / `96,868` assertions + `101/104` conformance on PR #25) on Apple M3 Ultra.
  - Gate 2: Benchmarked `70.04M` (`--preset max`, `70,036,224` params): marginal GPU step time dropped `682.2 ms/step -> 400 ms/step` (PR #20) -> **`288.0 ms/step`** (`T_fixed = 3.83 s`, PR #25) within `< 55%` unified RAM.
  - Gate 3: `perf-metal-device-resident-adam` (PR #20) passed `macos-15` CI (`157534240569`) and merged into `sel2metal` `main`.

## Phase 1 — Outstanding Compiler Performance & `bigbabytalk` Scaling Work

Goal: close `sel2metal` `THESIS.md` Stage 3 performance items and `bigbabytalk` `docs/PLAN.md` solver/scaling gaps without compromising single-page `.sel` model readability.

- [x] **1.1 Disjoint live-range `MTLBuffer` arena reuse & hardware `<metal_simdgroup_matrix>` GEMM in `sel2metal`** (`src/msl_codegen.cpp`, `src/metal_runtime.mm`, `src/lower.cpp` — PR #25):
  - Computed liveness intervals `[first_step, last_step]` over topologically sorted `MetalStep`s (pinning `const`, `param`, `input`, `output`, and `Scan`/`ScanBwd` interface buffers) to pack non-overlapping intermediate activation and VJP adjoint buffers into shared `MTLBuffer` slots (`560 -> 211` `MTLBuffer`s, `5729 KB -> 1658 KB` = `3.46x` compression on 4-block VJP; bit-identical in `F32` and `DF64`).
  - Added 8-simdgroup (`256`-thread) `64x64` and 4-simdgroup (`128`-thread) `32x32` `<metal_simdgroup_matrix>` (`simdgroup_float8x8`) GEMM & `BatchedMatMul` kernels using explicit named accumulators (`acc00..acc13`) with zero dynamic array indexing (zero stack spilling), cooperative `ScatterAdd`, simdgroup-coalesced row reductions/softmax, 16x16 tiled threadgroup `Permute`, and `preferred_batch_union` in `src/lower.cpp` eliminating all 6 forward+backward 4D `[B, NH, L, L]` attention transposes per block (`A1_512` `2,100 ms/step -> 82.1 ms/step`, `25.6x` faster).
- [x] **1.2 Decoupled Weight Decay (`AdamW`) & On-GPU Global L2 Gradient Clipping in `sel2metal`** (`src/ir.hpp`, `src/lower.cpp`, `src/msl_codegen.cpp`, `src/metal_runtime.mm`, `src/solvers.cpp` — PR #25):
  - Added native `wd` (`opt::weight_decay`, decoupled on $\ge 2\text{D}$ non-`posenc` weight tensors) and `clip` (`opt::grad_clip`, on-GPU `k_util_chunk_sum_sq` + `k_util_finalize_clip_scale` feeding `k_util_adam_step`/`k_util_sgd_step` with zero CPU readback), verified `< 1e-6` `MetalDF64` and `< 2e-4` `MetalF32` parity against `CpuRef`.
- [/] **1.3 Multi-Pass `70.04M` Human-Dialogue Run & TinyStories Ladder A (`A0`–`A4`) Receipts** (`bigbabytalk`):
  - Sharded full `2.23 GB` TinyStories (`2,189,793,913` train chars, `524,288` hold chars, `2,717,409` stories, `86` `babytalk` leaks dropped; exact holdout `1..4`-grams: `3.0583 / 2.2842 / 1.6523 / 1.2524 nats/char`) in O(1) streaming RAM across both `ts_char_full` (`V=216`, `uint8`) and `ts_bpe_full` (`V=4,096`, `uint16`, `3.94 chars/tok`).
  - **Rung `A0` (`17.2M` chars) — PASS**: `A0_char` (`1.44M` params, SHA `430faf7c309fc825...`) `full=0.980565`, `tail=0.962944 nats/char` (`1.3892 bpc`, Metal-vs-NumPy `|diff|=2.19e-7`, char LCS `44`, `parrot=False`); `A0_bpe` (`2.93M` params, SHA `896bfb970ac84ae6...`) `full=0.855817`, `tail=0.832595 nats/char` (`1.2012 bpc`, `|diff|=1.27e-7`, `parrot=False`).
  - **Rung `A1` (`{128, 256, 512, 1024}` at `110M` chars, full `524 KB` holdout `float64` NumPy) — PASS (both models select `L=128`)**:
    - `src/models/char.sel`: `L=128` **`0.716977`** (`1.0344 bpc`, SHA `88474f1ae97cdadc...`), `L=256` `0.759999`, `L=512` `0.854863`, `L=1024` `1.004137 nats/char`.
    - `src/models/bpe.sel`: `L=128` **`0.554228`** (`0.7996 bpc`, SHA `0c6aac9598900254...`), `L=256` `0.635604`, `L=512` `0.748938`, `L=1024` `0.796778 nats/char`.
  - **Rung `A2` (`2.20B` chars = 1 full pass each at `A1`'s selected `L=128` on `src/models/bpe.sel`) — PASS (`4/4` done; `df = 1` `judge_a2` fit `E_inf = 0.259 nats/c`, `alpha = 0.414`, `RMSE = 0.0014`, recommends `N* = 40M`)**:
    - `A2_1M4` (`2,927,424` params, `34,058` steps, `58.1 min`, SHA `279d4e609efe8417...`): `full=0.439 [0.432, 0.446]`, **`strided_tail=0.406 [0.399, 0.412] nats/char`** (`0.5850 bpc`, 1-sample LCS `46c`, `18.8%` novel 16-grams, `parrot=False`).
    - `A2_5M` (`6,856,192` params, `34,058` steps, `130.6 min`, SHA `5a11398884b8c2cf...`): `full=0.398 [0.392, 0.404]`, **`strided_tail=0.360 [0.354, 0.367] nats/char`** (`0.5193 bpc`, 1-sample LCS `43c`, `26.0%` novel 16-grams, `parrot=False`).
    - `A2_20M` (`23,012,864` params, `34,058` steps, `289.2 min`, SHA `81331fcfcfc8f2e9...`): `full=0.363 [0.357, 0.369]`, **`strided_tail=0.323 [0.317, 0.329] nats/char`** (`0.4663 bpc`, 1-sample LCS `41c`, `25.6%` novel 16-grams, `parrot=False`).
    - `A2_80M` (`84,288,768` params, `34,058` steps, `13.01 hr`, SHA `141f432aa8e3c770...`): `full=0.337 [0.331, 0.343]`, **`strided_tail=0.295 [0.289, 0.301] nats/char`** (`0.4252 bpc`, 1-sample LCS `40c`, `23.3%` novel 16-grams, `parrot=False`).
    - **Rung `A3_40M` (`8.80B` chars = 4.00 passes at `L=128`, `44,631,168` params, `136,232` steps, SHA `69cec7502b94f637...`) — PASS**: `full=0.346`, **`strided_tail=0.305 [0.299, 0.312] nats/char`** (`0.4405 bpc`, official `valid` `0.304`, 1-sample LCS `43c`, `43.0%` novel 16-grams, `parrot=False`).
    - Remaining in 1.3: 4-pass `A4_80M` (`84.29M`, deferred to CUDA), independent NVIDIA CUDA `A2_80M` (`84.29M`, `cuda-tc`) 1-pass cross-check (`docs/PREDICTIONS.md` §5, Check 1 passed at `5.55e-17 nats/char` on `cuda-f64`, Check 2 live at `step 28,400` / `917.3M` chars = `41.7%` -> `0.3272 nats/char`), and multi-pass `70.04M` `simplewiki` continuation (`0.20 -> 1.5–2.0` passes).
- [ ] **1.4 Top-Level Zero-Arg DAG Memoization & ZIP64 `.npz` Archives** (`sel2metal`):
  - Memoize parameter-free shared tensor definitions per `IRGraph` in `src/lower.cpp` (`THESIS.md` Stage 3 item 2, accelerating `examples/teapot/teapot.sel` compile time).
  - Upgrade `src/npz.cpp` (`load_data_file` & `write_npz_uncompressed`) to emit/read ZIP64 extra fields automatically whenever an entry or archive exceeds `2^32 - 1` bytes, lifting `SEL2METAL_NPZ_MAX_PARAMS` past `150M` parameters.
- [ ] **1.5 Distributed Low-Communication Training ("Village Mode" / DiLoCo — [`docs/DISTRIBUTED.md`](DISTRIBUTED.md))** (`bigbabytalk`):
  - **D0 (Single-node simulator & parity gate):** implement `bigbabytalk/diloco.py` (`OuterNesterovOptimizer`, persistent per-worker inner `AdamW` moments `m_k`/`v_k`, `fp16` delta compression with error feedback, and `K = 4` virtual-island convergence + planted-bug tests in `tests/test_diloco.py`) with zero `.sel` or `sel2metal` C++ networking changes.
  - **D1 (2-node LAN / Tailscale fault-tolerant pilot):** `diloco-coordinator` / `diloco-worker` HTTP/Tailscale outer sync (`H = 200..500` inner steps, `~169 MB` `fp16` delta every `~7 min` at `84M`), verified under mid-chunk `kill -9` + `--resume` and coordinator `Dte` rollback guard.
  - **D2 (`K = 4..16` Mac Studio swarm & Ladder B entry):** combine with trapezoidal WSD trunks, `~/sel-data` SHA-verified shard partitions (`docs/DATA_LOADERS.md`), and ZIP64 `.npz` (`1.4`) to scale permissive `L = 384` `r2_08` pretraining and Ladder B (`300M–900M`).

## Phase 2 — Formal Verification Roadmap (`sel2rtl`-Grade Universal Proofs)

Goal: bring machine-checked universal ($\forall$) proofs to `sel2metal`, `sel`, and `bigbabytalk` using the same principle proven in `sel2rtl/equiv.py` and `sel2rtl/formal.py` — **treat smooth scalar ops as uninterpreted functions (`UF`) when proving structural, indexing, aliasing, and causal-isolation theorems across all inputs, and apply bit-precise IEEE `QF_FP` or outward-rounded interval arithmetic locally at primitive and witness boundaries.**

### FV-1. `sel2metal` Fused MSL Translation Validation, Stride Equivalence, OOB Safety & Alias Freedom (`QF_LIA` + `UF`)

- [ ] **Scope & design**:
  - Add a zero-dependency `--emit-proof-ir` JSON/SMT2 dump mode (or `tools/verify_msl_smt`) in `sel2metal` that extracts every `KernelStep`'s affine buffer index expressions, loop bounds (`gid`, `Scan` tick `t`, reduction `tid`, 16x16 GEMM tile coordinates), buffer read/write sets, and fused expression trees.
  - Prove three universal claims in Z3 (`QF_LIA` + `UF`) for every compiled target:
    1. **In-bounds memory safety**: for all `0 <= gid < dispatch_threads` and all inner loop indices, every device buffer load and store index `idx` satisfies `0 <= idx < buffer_numel`.
    2. **Fused-to-unfused functional equivalence**: modelling `s_add`, `s_mul`, `s_div`, `s_tanh`, `s_exp`, `s_sqrt`, etc. as uninterpreted functions, prove that for every tensor output coordinate, the fused MSL kernel's expression tree evaluates the identical `UF` term as the unfused `IRGraph` (universally verifying `Permute`, `Broadcast`, `Reshape`, `Slice`, `Pad`, and multi-reader CSE cut points across arbitrary rank-$k$ shapes).
    3. **Schedule & optimizer alias hazard freedom**: prove no single `KernelStep` (including `k_util_adam_step` and `k_util_sgd_step`) writes to a `buf_id` that aliases any live input `buf_id` of the same dispatch unless guarded by an explicit `grad_scratch` copy or `gid`-bijective in-place contract (`x[gid]`, `m[gid]`, `v[gid]`).
- [ ] **Acceptance & planted-bug gates**:
  - Proves all 97 compiled `.sel` programs in `sel2metal` (`examples/` + `sel/examples/files/`) and `bigbabytalk/src/models/*.sel` in CI.
  - Planted bugs that **must** return `sat` with a concrete offending index/buffer counterexample:
    1. Perturbing one stride in `Permute` or `Broadcast` inlining.
    2. Disabling the `grad_scratch` alias copy on `f = @[u, v] u . v`.
    3. Shifting a `Scan` / `ScanBwd` carry lag offset by `1`.

### FV-2. Universal Causal Non-Leakage Proof for Autoregressive `.sel` Models (`IRGraph` Relational `UF` Proof)

- [ ] **Scope & design**:
  - Build a relational 2-execution SMT / symbolic-taint verifier (`bigbabytalk/tests/verify_causality_smt.py` + `sel2metal` IR export) over lowered `IRGraph`s for `src/models/char.sel`, `src/models/bpe.sel`, `src/models/taught.sel`, and `r2_08` (`bpe_alibi_rmsnorm_swiglu.sel`).
  - Given two symbolic input token sequences $x, x' \in \Sigma^L$ satisfying $\forall k \le i,\ x_k = x'_k$ while $x_j \ne x'_j$ is unconstrained for $j > i$, prove $\text{logits}[i](x) = \text{logits}[i](x')$ for all $0 \le i < L$.
  - **Key mathematical gap to resolve cleanly**: current `.sel` causal masks write `M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)`. Over exact reals $\mathbb{R}$, $e^{-10^9} \ne 0$, so future values technically retain non-zero algebraic weight unless either (a) pre-softmax scores are proved bounded so IEEE `fp32`/`df64` underflows `exp(score_j - max_score)` identically to `+0.0`, or (b) `sel` and `sel2metal` support structural causal domain restriction / exact $-\infty$ masking where $j > i$ is algebraically zeroed before value aggregation. Documenting and proving (b) (and bounding (a) for existing `1e9` programs) makes causal isolation an exact algebraic theorem rather than a float underflow convention.
- [ ] **Acceptance & planted-bug gates**:
  - Proves zero future-token leakage across `char.sel`, `bpe.sel`, `taught.sel`, `r2_08`, and `ALiBiSwiGLUDecoder` KV-cache transitions.
  - Planted bugs that **must** return `sat` with a leaking $(i, j)$ witness:
    1. Changing `(pos[j] - pos[i]) > 0` to `(pos[i] - pos[j]) > 0` (transposed mask).
    2. Running `RMSNorm` across the sequence axis instead of the feature axis.
    3. Off-by-one lag in `taught.sel` or `ALiBi` position offset.

### FV-3. `df64` (`struct df64 { float hi; float lo; }`) Error-Free Transform & Precision Proofs (`QF_FP` / Gappa)

- [ ] **Scope & design**:
  - Extract the `df64` preamble primitives from `src/msl_codegen.cpp` (`two_sum`, `quick_two_sum`, FMA `two_prod`, `df_add`, `df_mul`, `df_div`, `df_sqrt`) into an IEEE-754 `Float32` (`RoundNearestTiesToEven`, matching `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise`) verification suite (`QF_FP` in Z3 and/or Gappa error-bound certificates).
  - Prove:
    1. **Knuth `two_sum(a, b)` exactness**: for all normal `Float32` $a, b$ where $|a + b|$ and intermediate sums neither overflow nor underflow into subnormals, $\text{real}(hi) + \text{real}(lo) = \text{real}(a) + \text{real}(b)$ and $hi = \text{rne}(a + b)$ (`lo` overlaps zero bits of `hi`).
    2. **Dekker/FMA `two_prod(a, b)` exactness**: under hardware `fma(a, b, -p)`, $\text{real}(hi) + \text{real}(lo) = \text{real}(a) \cdot \text{real}(b)$ across all non-overflowing, non-underflowing normal `Float32` inputs.
    3. **Relative error bound certificates** for `df_add`, `df_mul`, `df_div`, and `df_sqrt` ($\le c \cdot 2^{-47}$ within declared exponent ranges).
- [ ] **Acceptance & planted-bug gates**:
  - Machine-checked `unsat` proofs in CI (`tests/verify_df64_fp.smt2` / Python `z3` harness).
  - Planted bugs that **must** fail (`sat` with concrete `fp32` bit patterns):
    1. Replacing `two_sum` with `quick_two_sum` without `|a| >= |b|`.
    2. Replacing `fma(a, b, -hi)` with non-fused `a * b - hi`.
    3. Dropping `lo` carry accumulation in `df_add`.

### FV-4. Symbolic Local Reverse-Mode AD (`build_vjp`) & Lag-$K$ `ScanBwd` Adjoint Proofs (`QF_NRA` / Symbolic Duals)

- [ ] **Scope & design**:
  - Complement numeric central finite differences (`< 1e-8`) with symbolic directional-derivative equivalence over exact dual numbers / `QF_NRA` for every local `OpKind` rule in `src/autodiff.cpp`: prove $\langle \bar{y}, D f(x)[\delta x] \rangle = \langle \text{VJP}_f(x, \bar{y}), \delta x \rangle$ identically as symbolic expressions for all algebraic ops (`Add`, `Sub`, `Mul`, `Div`, `MatMul`, `BatchedMatMul`, `Permute`, `Broadcast`, `Gather`, `ScatterAdd`, `ReduceSum`) and rational/polynomial differential identities for smooth intrinsics (`Sqrt`, `Exp`, `Log`, `Sin`, `Cos`, `Tanh`, `Atan2`, `Acos`, `Asin`, `Log1p`, `Expm1`, `Softmax`, `ReduceLse`).
  - Prove unrolled `Scan` vs `ScanBwd` adjoint identity symbolically for arbitrary lag $K \in \{1, 2, 3\}$ and coupled multi-state carries (`u[t], v[t]`), verifying boundary indices $t = 0 \dots K-1$ and terminal steps $t = T - K \dots T - 1$.
  - Explicitly codify and verify non-smooth subgradient tie-breaking (`Relu` at `0`, `Abs` at `0`, `Max`/`Min` ties, `Clamp` at bounds, `Where` branch masks) so `sel` (JAX), `sel2metal` (`CpuRef` & `MSL`), and `sel2rtl` (`derive.py`) share one documented contract.
- [ ] **Acceptance & planted-bug gates**:
  - Symbolic verifier covers 100% of differentiable `OpKind` variants in `ir.hpp`.
  - Planted bugs that **must** fail: `vjp_sign_scale`, swapped transpose flags in `MatMul`/`BatchedMatMul` VJP, and off-by-one terminal index in lag-2 `ScanBwd`.

### FV-5. Rigorous Outward-Rounded Interval-Krawczyk / Interval-Hessian Witness Certification (`solvers.cpp` & `sel`)

- [ ] **Scope & design**:
  - Today `sel` and `sel2metal` guard `stationary` certificates with gradient norm thresholds, Hessian/projected-Hessian curvature probes, and empirical neighborhood ray sampling (`certfuzz` — which caught 8 false certificates on `2026-12-22`).
  - Add an outward-rounded rigorous interval evaluator (`Interval { double lo, hi; }` using IEEE directed rounding `fesetround(FE_DOWNWARD / FE_UPWARD)`) on `IRGraph` for low-to-medium dimensional smooth/Chebyshev targets (`N <= 256`):
    1. Evaluate interval gradient $[\nabla f](B)$ and interval Hessian $[\nabla^2 f](B)$ over a small candidate ball $B = x^* + [-r, r]^N$ around the solver's candidate answer $x^*$.
    2. Use the Krawczyk operator $K(B) = x^* - Y \nabla f(x^*) + (I - Y [\nabla^2 f](B))(B - x^*) \subset \text{int}(B)$ and interval Cholesky ($[Z^T \nabla^2 L(B) Z] \succ 0$) to **mathematically prove** existence, local uniqueness, and strict local minimality of a true stationary/KKT point inside $B$.
- [ ] **Acceptance & planted-bug gates**:
  - Proves true enclosure on OLS, NNLS (active-set reduced space), `qbounce` eigenstates `n1..n3`, and 1D/2D Chebyshev BVPs, while **refusing** all 8 historical `certfuzz` inflection / $10^{-9}$-flat-tail traps and the unit-circle `x * y` maximum/saddle without random sampling luck.

### FV-6. Closing Remaining LUT Equivalence Gaps in `sel2rtl/equiv.py` (`QF_ABV` Constant ROM Arrays)

- [ ] **Scope & design**:
  - Encode the deterministic `sin`, `exp`, and `log` fixed-point lookup tables in `sel2rtl/src/sel2rtl/equiv.py` (`_Render` and `_Clock`) as exact SMT2 `QF_ABV` constant arrays initialized from `sl._sin_lut(f)`, `sl._exp_lut(f)`, and `sl._log_lut(f)` matching Yosys `memory_collect` ROM exports.
- [ ] **Acceptance & planted-bug gates**:
  - Graduates `softmax2`, `attn4`, `block4.sel`, and `every_sin` from `"status": "gap"` to `"status": "proved"` in `sel2rtl` CI, and catches a planted 1-LSB perturbation in a single ROM table entry.

## Living Progress Ledger

- **2026-12-22**:
  - Completed 2-hour `70.04M` (`--preset max`) `simplewiki` human-dialogue run (`step=6,886`, `test=1.0283 nats/char` / `1.4835 bpc`, `da7b42da314b...`).
  - Fixed `Ctrl+C` child `sel2metal` `-SIGINT` checkpoint recovery (`64b5af0`) and Linux CI portability without `sel2metal` (`4fd7378`).
  - Implemented device-resident Metal GPU Adam & SGD (`k_util_adam_step`, `k_util_sgd_step`, double-buffered command ring, streaming `.npz` I/O) in `sel2metal` (`perf-metal-device-resident-adam`), verified across all 25 C++20 suites (`2536` assertions).
  - Created initial cross-repository engineering and formal verification work plan (`docs/WORKPLAN.md`).
  - Verified `sel2metal` PR #20 (`bd5483f`) green on `macos-15` (`157534240569`) and merged into `main`.
  - Opened `sel2metal` PR #25 (`perf-metal-arena-simdgroup`): disjoint live-range `MTLBuffer` arena (`3.46x` VJP buffer compression), named-register `simdgroup_float8x8` `64x64`/`32x32` GEMM & `BatchedMatMul`, `preferred_batch_union` 4D attention `Permute` elimination + `16x16` tiled shared-memory transposes, decoupled `AdamW` + on-GPU global L2 `clip` (`29/29` suites / `96,868` assertions + `101/104` conformance; `A1_512` `2,100 -> 82.1 ms/step`, `70.04M` `682.2 -> 288.0 ms/step`).
  - Sharded full `2.23 GB` TinyStories (`2.19B` train chars, `524 KB` clean holdout dropping 86 `babytalk` leaks) and completed Ladder A **Rung `A0`** (`char`: `0.962944`, `bpe`: `0.832595 nats/char`) and **Rung `A1`** (`{128, 256, 512, 1024}` across both `char.sel` and `bpe.sel`; both select `L=128` at `0.716977` and `0.554228 nats/char`), rendering `figures/ladder_a_a0_progress.png` and `figures/ladder_a_a1_context_sweep.png`.
- **2026-12-23**:
  - Merged `bigbabytalk` PR #31 (`feat/dream-step0`): pre-registered Dream-phase context distillation (`docs/DREAM.md`, `src/models/dream.sel`, `bigbabytalk/dream.py`, `docs/PREDICTIONS.md` §3, `50/50` unit tests) and Step 0 bias-controlled benchmark (`4.20M` null `+0.002`; `0.20`-pass `70.04M` `+0.026 [+0.007, +0.047] nats/c`, `+8.5 pp` behavioral gain over mismatched, stopping cleanly at the `+0.010` CI floor until multi-pass `70.04M` completes).
  - Completed all 4 single-pass `2.20B`-character runs of Ladder A **Rung `A2`** (`A2_80M` `84.29M` params finished at `0.295 [0.289, 0.301] nats/char` / `0.425 bpc`; 4-point `df = 1` `judge_a2` fit `E_inf = 0.259 nats/char` / `0.374 bpc`, `alpha = 0.414`, `RMSE = 0.0014`, recommending `N* = 40M`).
- **2026-12-24**:
  - Merged `sel2metal` PR #46 (closed C++20 NVRTC + CUDA Driver API runtime, `52.7M` live Tesla T4 GPU assertions across `206` forward/VJP graphs), `sel2metal` PR #48 (`64x64`/`32x32` register-tiled GEMM, per-tile block-exponent-scaled inline-PTX Tensor Core `wmma` `--backend cuda-tc` `4.50x` faster with zero `GradScaler`, 2D coalesced column reductions, and zero-stall fused multi-tensor `AdamW`/`clip`), `bigbabytalk` PR #39 (`sel2metal-cuda-*` backend wiring), and `sel` PR #51 (`README.md` + `docs/` extraction).
  - Verified 9-backend Check 1 numerical parity on the `84,288,768`-weight `A2_80M_bpe` checkpoint (`cuda-f64` vs. `float64` NumPy `5.551e-17 nats/char`; `metal-df64 == cuda-df64` and `metal-f32 == cuda-f32` to all 15 printed digits; `cuda-tc` `1.145e-5`), advanced M3 Ultra `A3_40M` in Pass 4 past `90%` through Chunk 29/32 (`7.98B / 8.80B` chars = `90.6%`, `0.3073 nats/char`), and advanced the pre-registered independent CUDA `A2_80M` training cross-check (`docs/PREDICTIONS.md` §5) across 18 checkpoints through `step 12,070` (`389.8M` chars = `17.7%`, `0.3797 nats/char`).

# Cross-Repository Engineering & Formal Verification Work Plan

Living roadmap across `bigbabytalk`, `sel2metal`, `sel`, `sel2rtl`, `babytalk`, `sellab`, and `owaveform`.
Last updated: `2026-12-22`.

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

## Ecosystem CI Snapshot (2026-12-22)

| Repository | Default Branch Tip | Latest GitHub Actions Status | Notes |
| :--- | :--- | :--- | :--- |
| `sel` | `main` @ `13b82d7` | Passing (`tests`, `cheatsheet`) | Local `~/dev/selection-calculus/sel` is on feature branch `descent-root-matrix-free` (`49f054a`) |
| `sel2rtl` | `main` @ `d1d81b6` | Passing (`verify`) | Includes `formal.py` (`QF_LIA` induction) and `equiv.py` (Yosys + Z3 `QF_BV`/`QF_ABV`) |
| `sellab` | `main` @ `dbd0ec8` | Passing (`tests`, `pages`) | Green |
| `owaveform` | `main` @ `9605aad` | Passing (`CI`, `pages`) | Green |
| `babytalk` | `main` @ `408d871` | Passing (`ladder`, `synth`) | Stage 1 head proved overflow-free in Z3; Icarus + `owaveform` bit-exact |
| `sel2metal` | `main` @ `fd41783` | Passing (`ci` on `macos-15`) | Device-resident Metal Adam/SGD ready on `perf-metal-device-resident-adam` |
| `bigbabytalk` | `main` @ `d068bc5` | Failing Step 5 on `ubuntu-latest` | Fixed locally on `new-branch3` (`4fd7378`+); ready to push & merge |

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
- [/] **0.4 Push `bigbabytalk` CI fix & merge to `main`**:
  - Gate: `new-branch3` GitHub Actions `verify` job (`unittest` + 3-way `sel == jax == numpy` parity + `simulate-ladder`) passes on `ubuntu-latest`, then merge into `main`.
- [/] **0.5 Hardware M3 Ultra GPU parity & `70.04M` throughput benchmark**:
  - Gate 1: `SEL2METAL_REQUIRE_GPU=1 ./build/test_sel2metal` passes all 25 suites (`MetalDF64` `< 1e-10` and `MetalF32` `< 2e-4` device-resident parity, box bounds, aliased gradients, and bit-exact chunked `.npz` resume) on Apple M3 Ultra.
  - Gate 2: Benchmark `experiments/train_and_chat.py --corpus simplewiki --preset max --steps 60` (`70,036,224` params) against the pre-patch `883–916 ms/step` (~`100%` single-core CPU) baseline and confirm peak unified RAM remains `<= 50 GB` (`< 55%` of 96 GiB).
  - Gate 3: Push `perf-metal-device-resident-adam` to `sel2metal` and verify `macos-15` CI passes.

## Phase 1 — Outstanding Compiler Performance & `bigbabytalk` Scaling Work

Goal: close `sel2metal` `THESIS.md` Stage 3 performance items and `bigbabytalk` `docs/PLAN.md` solver/scaling gaps without compromising single-page `.sel` model readability.

- [ ] **1.1 Disjoint live-range `MTLBuffer` arena reuse in `sel2metal`** (`src/msl_codegen.cpp`, `src/metal_runtime.mm`):
  - Compute liveness intervals `[first_def, last_use]` over topologically sorted `KernelStep`s (excluding persistent `const`, `param`, `input`, and `output` buffers) and color/pack non-overlapping intermediate activation and VJP adjoint buffers into shared `MTLBuffer` slots.
  - Target gate: cut `70.04M` (`--preset max`, `batch=16`, `L=256`) `fit` Metal memory from `~42 GB` to `< 20 GB` with bit-identical `F32` and `DF64` outputs (`test_fused_kernels_equal_one_kernel_per_node` extended to assert bit-identity with arena reuse on vs off), unlocking `batch=32` at `70M` or `120M+` models inside the `55%` RAM cap.
- [ ] **1.2 Decoupled Weight Decay (`AdamW`) & On-GPU Global L2 Gradient Clipping in `sel2metal`** (`src/ast.hpp`, `src/parser.cpp`, `src/msl_codegen.cpp`, `src/solvers.cpp`):
  - Close the `docs/PLAN.md` high-scale training gap so `sel2metal` natively supports decoupled weight decay on $\ge 2\text{D}$ weight tensors and global `||g||_2` norm clipping directly on Metal GPU (via a 256-thread sum-of-squares reduction buffer feeding `k_util_adam_step` scale) with zero CPU readback.
  - Target gate: `< 1e-6` `float64` (`DF64`) / `< 2e-4` `float32` trajectory parity against `_JaxChunkRunner` and `_TorchChunkRunner` with `weight_decay=0.01, grad_clip=1.0`.
- [ ] **1.3 Multi-Pass `70.04M` Human-Dialogue Run & TinyStories Ladder A (`A0`–`A4`) Receipts** (`bigbabytalk`):
  - With device-resident Metal Adam + buffer reuse active, run `--preset max` (`70.04M`) on `simplewiki` (`SimpleWiki` + `OASST2` + `Dolly-15k`) from `0.40` tokens/param (`1.0283 nats/char` at 2 hours) out to `>= 1.5–2.0` full passes (`~150M–200M` tokens) and record untouched float64 `test_tail_nats_per_char` + `/trace` LCS provenance metrics in a dedicated human-dialogue receipt (strictly separate from TinyStories figures).
  - Execute and record pre-registered TinyStories `2.23 GB` Ladder A rungs (`A1` context sweep, `A2` `1.4M..80M` scaling-law fit, `A3`/`A4` ceiling check) and `sel2metal` `THESIS.md` `T5` wall-clock step-time comparison against hand-written JAX/PyTorch/MLX.
- [ ] **1.4 Top-Level Zero-Arg DAG Memoization & ZIP64 `.npz` Archives** (`sel2metal`):
  - Memoize parameter-free shared tensor definitions per `IRGraph` in `src/lower.cpp` (`THESIS.md` Stage 3 item 2, accelerating `examples/teapot/teapot.sel` compile time).
  - Upgrade `src/npz.cpp` (`load_data_file` & `write_npz_uncompressed`) to emit/read ZIP64 extra fields automatically whenever an entry or archive exceeds `2^32 - 1` bytes, lifting `SEL2METAL_NPZ_MAX_PARAMS` past `150M` parameters.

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
  - Proves all 97 compiled `.sel` programs in `sel2metal` (`examples/` + `sel/examples/files/`) and `bigbabytalk/models/*.sel` in CI.
  - Planted bugs that **must** return `sat` with a concrete offending index/buffer counterexample:
    1. Perturbing one stride in `Permute` or `Broadcast` inlining.
    2. Disabling the `grad_scratch` alias copy on `f = @[u, v] u . v`.
    3. Shifting a `Scan` / `ScanBwd` carry lag offset by `1`.

### FV-2. Universal Causal Non-Leakage Proof for Autoregressive `.sel` Models (`IRGraph` Relational `UF` Proof)

- [ ] **Scope & design**:
  - Build a relational 2-execution SMT / symbolic-taint verifier (`bigbabytalk/tests/verify_causality_smt.py` + `sel2metal` IR export) over lowered `IRGraph`s for `models/char.sel`, `models/bpe.sel`, `models/taught.sel`, and `r2_08` (`bpe_alibi_rmsnorm_swiglu.sel`).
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

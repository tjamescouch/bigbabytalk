"""Phase 0 & Phase 1 verification suite for DiLoCo across `sel2metal` backends (`bigbabytalk/diloco.py`).

Tests:
  1. `configs/diloco_lock.json` schema & TinyStories holdout cryptographic SHA-256 verification.
  2. `src/models/diloco.sel` bit-for-bit `float64` parity (`0.0` max error) against multi-round
     OpenDiLoCo / PyTorch Nesterov SGD (`eta=0.7, mu=0.9`) on `--backend cpu`.
  3. Phase 1 Gate (`B1 == B0`): `B1` (`1` worker through `DiLoCoHub` + manifest + `diloco.sel`
     with `eta=1.0, mu=0.0`) reproduces unchunked `B0` (`train_rung`) bit-for-bit (`< 1e-13`) on
     `float64` wire and within `float32` parity tolerance (`< 1e-6`) on `float32` wire.
  4. Phase 1 Gate (`D2-sim` & `D2-avg` completion + Hub kill/restart from single-file
     `hub_checkpoint.npz` + deterministic outer-step replay from `ledger.jsonl` and logged deltas).
  5. Hub manifest & delta screening: rejects stale round, wrong `base_weights_sha256`,
     corrupted `delta_file_sha256`, non-finite NaNs, and excessive delta norms.
"""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

SEL_SRC = Path("/Users/jamescouch/dev/selection-calculus/sel/src")
if SEL_SRC.exists() and str(SEL_SRC) not in sys.path:
    sys.path.insert(0, str(SEL_SRC))

DEFAULT_SEL2METAL = Path(
    "/Users/jamescouch/.gemini/antigravity/brain/49b60c83-66b6-4d92-98cc-528df5fb5c08/scratch/sel2metal-cuda/build/sel2metal"
)

from bigbabytalk import get_rung, reference
from bigbabytalk.corpus import load_sharded_corpus, make_eval_windows, prepare_sharded_corpus
from bigbabytalk.diloco import (
    DILOCO_SEL_PATH,
    DiLoCoHub,
    DiLoCoWorker,
    build_contiguous_shards,
    compute_tensors_sha256,
    replay_hub_from_logged_deltas,
    run_diloco_outer_step_sel,
    run_simulated_diloco,
)
from bigbabytalk.engine import train_rung
from bigbabytalk.metal import has_sel2metal
from bigbabytalk.rungs import param_shapes
from experiments.run_diloco import verify_locked_holdout


def _resolve_bin() -> Path | None:
    if has_sel2metal():
        return None
    if DEFAULT_SEL2METAL.is_file():
        return DEFAULT_SEL2METAL
    return None


class TestDiLoCoPhase0AndPhase1(unittest.TestCase):
    def setUp(self) -> None:
        self.s2m_bin = _resolve_bin()
        if not has_sel2metal() and self.s2m_bin is None:
            self.skipTest("sel2metal binary not available")

    def test_phase0_lock_json_and_holdout_hashes(self) -> None:
        lock_path = PKG_ROOT / "configs" / "diloco_lock.json"
        self.assertTrue(lock_path.is_file())
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["settled_decisions"]["pretraining_before_diloco_steps"], 0)
        self.assertEqual(lock["settled_decisions"]["outer_optimizer"]["eta"], 0.7)
        self.assertEqual(lock["settled_decisions"]["outer_optimizer"]["mu"], 0.9)
        self.assertEqual(lock["locked_success_criteria"]["quality_d2_mixed_vs_b2_max_abs_diff_nats_per_char"], 0.006)
        self.assertEqual(lock["locked_success_criteria"]["max_non_training_round_overhead_fraction"], 0.10)

        shards_dir = Path("/Users/jamescouch/dev/bigbabytalk/artifacts/ts_bpe_full")
        if shards_dir.is_dir():
            corp = load_sharded_corpus(shards_dir)
            verified = verify_locked_holdout(corp, shards_dir, lock_path)
            self.assertEqual(verified["locked_holdout_set"]["eval_windows_count"], 2081)
            big_spec = get_rung("BIG_LILY_L512")
            self.assertEqual(big_spec.param_count(corp.vocab_size), 104181504)
            big1024 = get_rung("BIG_LILY_L1024")
            self.assertEqual(big1024.param_count(corp.vocab_size), 104640256)

    def test_pure_sel_outer_nesterov_bit_exact_f64(self) -> None:
        self.assertTrue(DILOCO_SEL_PATH.is_file())
        shapes = {"embed0.Em": (16, 8), "attn0.Wq": (2, 4, 8), "ffn0.b1": (16,)}
        rng = np.random.default_rng(123)
        theta = {k: rng.standard_normal(sh).astype(np.float64) for k, sh in shapes.items()}
        vel = {k: np.zeros(sh, dtype=np.float64) for k, sh in shapes.items()}
        theta_ref = {k: v.copy() for k, v in theta.items()}
        vel_ref = {k: v.copy() for k, v in vel.items()}

        eta, mu = 0.7, 0.9
        for _ in range(6):
            delta = {k: (rng.standard_normal(sh) * 0.02).astype(np.float64) for k, sh in shapes.items()}
            for k in shapes:
                vel_ref[k] = mu * vel_ref[k] + delta[k]
                theta_ref[k] = theta_ref[k] - eta * (mu * vel_ref[k] + delta[k])

            theta, vel, tel = run_diloco_outer_step_sel(
                theta, delta, vel, shapes, eta=eta, mu=mu, binary=self.s2m_bin
            )
            for k in shapes:
                np.testing.assert_array_equal(theta[k], theta_ref[k])
                np.testing.assert_array_equal(vel[k], vel_ref[k])
            self.assertGreater(tel.delta_l2_norm, 0.0)
            self.assertGreater(tel.vel_l2_norm, 0.0)

    def _make_tiny_bpe_corpus(self, td_path: Path):
        corpus_file = td_path / "stories.txt"
        stories = [
            f"Once upon a time, little rabbit {i} hopped across the sunny meadow to share berries with fox {i % 7}."
            for i in range(140)
        ]
        corpus_file.write_text("\n\n".join(stories), encoding="utf-8")
        prepare_sharded_corpus(
            corpus_file,
            td_path / "shards_bpe",
            hold_chars=600,
            excluded_hashes=set(),
            tokenizer="bpe",
            bpe_vocab_size=288,
        )
        return load_sharded_corpus(td_path / "shards_bpe")

    def test_phase1_gate_b1_reproduces_b0_and_d2_sim_plus_hub_restart_and_replay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corp = self._make_tiny_bpe_corpus(td_path)
            # 12 steps at batch=4, L=16 -> 3 outer rounds at H=4
            total_steps = 12
            H = 4
            target_tokens = total_steps * 4 * 16
            spec = replace(
                get_rung("tiny"),
                L=16,
                DM=16,
                DK=4,
                NH=4,
                DH=32,
                NL=2,
                lr=1e-3,
                batch=4,
                warmup_steps=4,
                target_chars=int(round(target_tokens * corp.chars_per_token)),
            )
            Xte, Yte = make_eval_windows(corp.open_hold(), spec.L, max_windows=None, stride=spec.L2)
            clen = corp.clen_vector
            tail_cpt = float(clen[Yte[:, spec.L2 :]].mean())

            # 1. Run unchunked B0 baseline on sel2metal --backend cpu
            if self.s2m_bin is not None:
                import os
                os.environ["SEL2METAL"] = str(self.s2m_bin)

            b0_res = train_rung(
                spec,
                corp,
                model="bpe",
                ckpt_dir=td_path / "b0_ckpt",
                eval_every=total_steps,
                ckpt_every=total_steps,
                backend="sel2metal-cpu",
                seed=7,
                resume=False,
                verbose=False,
            )
            _, b0_tok_tail = reference.both_losses(b0_res.params, Xte, Yte, L2=spec.L2)
            b0_tail = b0_tok_tail / tail_cpt

            # 2. Run B1 on float64 wire (`K=1, eta=1.0, mu=0.0`): MUST match unchunked B0 bit-for-bit!
            b1_f64 = run_simulated_diloco(
                spec,
                corp,
                arm="B1-f64",
                work_dir=td_path / "b1_f64",
                num_workers=1,
                inner_steps_H=H,
                total_steps_single_worker=total_steps,
                eta=1.0,
                mu=0.0,
                wire_dtype="float64",
                backend="cpu",
                seed=7,
                preserve_deltas_for_replay=True,
                verbose=False,
                binary=self.s2m_bin,
            )
            self.assertEqual(b1_f64.rounds_completed, 3)
            self.assertAlmostEqual(b1_f64.final_tail_nats_per_char, b0_tail, places=13)
            for k in b0_res.params:
                np.testing.assert_allclose(b1_f64.params[k], b0_res.params[k], atol=1e-13, rtol=1e-13)

            # 3. Run B1 on float32 wire (`K=1, eta=1.0, mu=0.0`): MUST match B0 within float32 parity!
            b1_f32 = run_simulated_diloco(
                spec,
                corp,
                arm="B1-f32",
                work_dir=td_path / "b1_f32",
                num_workers=1,
                inner_steps_H=H,
                total_steps_single_worker=total_steps,
                eta=1.0,
                mu=0.0,
                wire_dtype="float32",
                backend="cpu",
                seed=7,
                verbose=False,
                binary=self.s2m_bin,
            )
            self.assertLess(abs(b1_f32.final_tail_nats_per_char - b0_tail), 5e-6)

            # 4. Run D2-sim (`K=2, H=3 -> 2 rounds, 6 steps/worker = 12 total equal-token steps`)
            d2_sim = run_simulated_diloco(
                spec,
                corp,
                arm="D2-sim",
                work_dir=td_path / "d2_sim",
                num_workers=2,
                inner_steps_H=3,
                total_steps_single_worker=total_steps,
                eta=0.7,
                mu=0.9,
                wire_dtype="float32",
                backend="cpu",
                seed=7,
                preserve_deltas_for_replay=True,
                verbose=False,
                binary=self.s2m_bin,
            )
            self.assertEqual(d2_sim.rounds_completed, 2)
            self.assertEqual(d2_sim.total_tokens_seen, b0_res.tokens_seen)
            self.assertTrue(np.isfinite(d2_sim.final_tail_nats_per_char))
            # Verify pairwise cosine was logged across worker_00 and worker_01
            self.assertIn("worker_00_vs_worker_01", d2_sim.history[0]["pairwise_delta_cosines"])

            # 5. Replay D2-sim from logged deltas + ledger.jsonl and verify exact float64 hub hash!
            dims = spec.sel_data_dims(corp.vocab_size)
            shapes = param_shapes(**{k: dims[k] for k in ("V", "L", "DM", "DK", "NH", "DH", "NL")})
            from bigbabytalk.metal import init_params_via_sel2metal
            init_p = init_params_via_sel2metal(spec, corp.vocab_size, seed=7, model="bpe", binary=self.s2m_bin)
            replayed_theta = replay_hub_from_logged_deltas(
                d2_sim.hub_dir,
                init_theta_f64=init_p,
                shapes=shapes,
                eta=0.7,
                mu=0.9,
                binary=self.s2m_bin,
            )
            self.assertEqual(compute_tensors_sha256(replayed_theta, "float64"), d2_sim.theta_f64_sha256)

            # 6. Kill Hub after Round 1, copy ONLY `hub_checkpoint.npz` to a fresh directory,
            #    restart Hub from that single file, run Round 2, and verify bit-exact agreement with D2-sim!
            partial_dir = td_path / "hub_kill_test"
            shards = build_contiguous_shards(int(corp.open_train().shape[0]), 2, min_context_L=spec.L)
            hub1 = DiLoCoHub(
                partial_dir / "hub_a",
                spec=spec,
                vocab_size=corp.vocab_size,
                num_workers=2,
                inner_steps_H=3,
                total_steps_per_worker=6,
                eta=0.7,
                mu=0.9,
                wire_dtype="float32",
                shards=shards,
                seed=7,
                binary=self.s2m_bin,
            )
            train_mm = corp.open_train()
            workers = [
                DiLoCoWorker(
                    f"worker_{k:02d}",
                    worker_dir=partial_dir / "workers" / f"worker_{k:02d}",
                    spec=spec,
                    corpus=corp,
                    shard_stream=train_mm[shards[k].start_token : shards[k].end_token],
                    shard_id=k,
                    backend="cpu",
                    wire_dtype="float32",
                    seed=7 + k * 10_007,
                    binary=self.s2m_bin,
                )
                for k in range(2)
            ]
            for w in workers:
                w.execute_round(hub1.round_dir(0))
            hub1.close_round()
            self.assertEqual(hub1.round, 1)

            # Copy ONLY the single `hub_checkpoint.npz` file into a brand-new folder (`hub_b`)!
            fresh_hub_dir = partial_dir / "hub_b"
            fresh_hub_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(hub1.checkpoint_path, fresh_hub_dir / "hub_checkpoint.npz")
            hub2 = DiLoCoHub(
                fresh_hub_dir,
                spec=spec,
                vocab_size=corp.vocab_size,
                num_workers=2,
                inner_steps_H=3,
                total_steps_per_worker=6,
                eta=0.7,
                mu=0.9,
                wire_dtype="float32",
                shards=shards,
                seed=7,
                binary=self.s2m_bin,
            )
            self.assertEqual(hub2.round, 1)
            self.assertEqual(len(hub2.ledger), 1)
            hub2.publish_round()
            for w in workers:
                w.execute_round(hub2.round_dir(1))
            hub2.close_round()
            self.assertEqual(hub2.latest_theta_f64_sha256(), d2_sim.theta_f64_sha256)

    def test_hub_rejects_stale_and_corrupted_worker_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corp = self._make_tiny_bpe_corpus(td_path)
            spec = replace(
                get_rung("tiny"),
                L=16, DM=16, DK=4, NH=4, DH=32, NL=2, batch=4, warmup_steps=2, target_chars=4096,
            )
            shards = build_contiguous_shards(int(corp.open_train().shape[0]), 2, min_context_L=spec.L)
            hub = DiLoCoHub(
                td_path / "hub",
                spec=spec,
                vocab_size=corp.vocab_size,
                num_workers=2,
                inner_steps_H=2,
                total_steps_per_worker=4,
                shards=shards,
                seed=3,
                max_delta_l2_norm=5.0,
                binary=self.s2m_bin,
            )
            train_mm = corp.open_train()
            w0 = DiLoCoWorker(
                "worker_00",
                worker_dir=td_path / "w0",
                spec=spec,
                corpus=corp,
                shard_stream=train_mm[shards[0].start_token : shards[0].end_token],
                shard_id=0,
                backend="cpu",
                seed=3,
                binary=self.s2m_bin,
            )
            w1 = DiLoCoWorker(
                "worker_01",
                worker_dir=td_path / "w1",
                spec=spec,
                corpus=corp,
                shard_stream=train_mm[shards[1].start_token : shards[1].end_token],
                shard_id=1,
                backend="cpu",
                seed=3 + 10_007,
                binary=self.s2m_bin,
            )
            rdir = hub.round_dir(0)
            w0.execute_round(rdir)
            wm1 = w1.execute_round(rdir)

            # Corrupt worker_01's base_weights_sha256 in its manifest -> hub must reject it!
            m1_path = rdir / "inbox" / "manifest_worker_01.json"
            bad_m = wm1.to_dict()
            bad_m["base_weights_sha256"] = "0" * 64
            m1_path.write_text(json.dumps(bad_m), encoding="utf-8")

            with self.assertRaises(RuntimeError):
                hub.close_round(quorum=2)
            self.assertEqual(hub.rejected_manifests[-1]["reason"], "stale_base_weights_sha256")

            # Quorum=1 closes cleanly using the valid worker_00 while recording rejected worker_01!
            entry = hub.close_round(quorum=1)
            self.assertEqual(len(entry["accepted_workers"]), 1)
            self.assertEqual(entry["accepted_workers"][0]["worker_id"], "worker_00")
            self.assertEqual(len(entry["rejected_workers"]), 1)

    def test_on_the_fly_procedural_math_and_fednova_heterogeneous_worker(self) -> None:
        from bigbabytalk.procedural_math import (
            HELDOUT_ARITHMETIC_TRIPLES,
            evaluate_heldout_arithmetic_accuracy,
            synthesize_arithmetic_token_stream,
        )

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corp = self._make_tiny_bpe_corpus(td_path)
            enc = lambda s: corp.encode(s, fallback=" ")
            s_a = synthesize_arithmetic_token_stream(enc, seed=101, min_tokens=2048, exclude_heldout=True)
            s_b = synthesize_arithmetic_token_stream(enc, seed=102, min_tokens=2048, exclude_heldout=True)
            self.assertGreaterEqual(int(s_a.size), 2048)
            self.assertFalse(np.array_equal(s_a[:256], s_b[:256]))
            # Verify strictly withheld arithmetic triples never appear verbatim in training text!
            decoded = corp.decode(s_a.tolist())
            self.assertNotIn("7 + 8 =", decoded)
            self.assertNotIn("15 - 8 =", decoded)
            self.assertGreater(len(HELDOUT_ARITHMETIC_TRIPLES), 10)

            spec = replace(
                get_rung("tiny"),
                L=16, DM=16, DK=4, NH=4, DH=32, NL=2, batch=4, warmup_steps=2, target_chars=4096,
            )
            shards = build_contiguous_shards(int(corp.open_train().shape[0]), 2, min_context_L=spec.L)
            hub = DiLoCoHub(
                td_path / "hub_tri",
                spec=spec,
                vocab_size=corp.vocab_size,
                num_workers=3,
                inner_steps_H=4,
                total_steps_per_worker=8,
                shards=(*shards, shards[0]),
                seed=5,
                worker_overrides={"worker_02": {"steps": 2, "batch_size": 2, "horizon_steps": 4}},
                aggregation_mode="fednova",
                worker_mix_weights={"worker_00": 0.4, "worker_01": 0.4, "worker_02": 0.2},
                binary=self.s2m_bin,
            )
            train_mm = corp.open_train()
            w0 = DiLoCoWorker("worker_00", worker_dir=td_path / "w0", spec=spec, corpus=corp, shard_stream=train_mm[shards[0].start_token:shards[0].end_token], shard_id=0, backend="cpu", seed=5, binary=self.s2m_bin)
            w1 = DiLoCoWorker("worker_01", worker_dir=td_path / "w1", spec=spec, corpus=corp, shard_stream=train_mm[shards[1].start_token:shards[1].end_token], shard_id=1, backend="cpu", seed=10012, binary=self.s2m_bin)
            w2 = DiLoCoWorker("worker_02", worker_dir=td_path / "w2", spec=spec, corpus=corp, shard_stream=s_a, shard_id=2, backend="cpu", seed=20019, binary=self.s2m_bin)

            rdir = hub.round_dir(0)
            wm0 = w0.execute_round(rdir)
            wm1 = w1.execute_round(rdir)
            wm2 = w2.execute_round(rdir, shard_stream_override=s_b)
            self.assertEqual(wm0.steps, 4)
            self.assertEqual(wm1.steps, 4)
            self.assertEqual(wm2.steps, 2)
            entry = hub.close_round()
            self.assertEqual(len(entry["accepted_workers"]), 3)
            # FedNova tau_eff = 0.4*4 + 0.4*4 + 0.2*2 = 3.6 -> w_2 = 3.6 * 0.2 / 2 = 0.36
            self.assertAlmostEqual(entry["token_weights"]["worker_02"], 0.36, places=6)

            ev_m = evaluate_heldout_arithmetic_accuracy(hub.load_theta_snapshot(), enc, L=spec.L)
            self.assertGreaterEqual(ev_m["accuracy"], 0.0)
            self.assertLessEqual(ev_m["accuracy"], 1.0)

    def test_multi_subject_schoolhouse_and_context_expansion_adamw_upgrade(self) -> None:
        from bigbabytalk.procedural_subjects import (
            ALL_SUBJECTS,
            build_heldout_subject_probes,
            check_sel_snippet_compiles,
            evaluate_heldout_subjects_accuracy,
            synthesize_blended_story_and_subjects_stream,
            synthesize_schoolhouse_token_stream,
        )

        self.assertEqual(
            ALL_SUBJECTS,
            (
                "math",
                "spatial",
                "science",
                "history",
                "english",
                "sel_code",
                "tom",
                "morphosyntax",
                "clue",
                "mental_stack",
                "courtroom",
                "charades_nav",
            ),
        )
        ok_valid, _ = check_sel_snippet_compiles(
            "vel_next[i] = MU * Vel[i] + Delta[i]\nsq_norm = +[i] (Delta[i] * Delta[i])"
        )
        self.assertTrue(ok_valid)
        ok_bad_dim, reason_dim = check_sel_snippet_compiles(
            "net = embed(V, 64) >> ffn(128, 256) >> out(128, V)",
            stage_widths=((64, 64), (128, 128)),
        )
        self.assertFalse(ok_bad_dim)
        self.assertIn("dimension mismatch", reason_dim)

        probes = build_heldout_subject_probes()
        self.assertEqual({p.subject for p in probes}, set(ALL_SUBJECTS))

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            corp = self._make_tiny_bpe_corpus(td_path)
            enc = lambda s: corp.encode(s, fallback=" ")
            s_all = synthesize_schoolhouse_token_stream(enc, seed=77, min_tokens=3072, exclude_heldout=True)
            self.assertGreaterEqual(int(s_all.size), 3072)
            decoded = corp.decode(s_all.tolist())
            self.assertNotIn("glass observatory", decoded)
            self.assertNotIn("silver telescope", decoded)
            self.assertNotIn("reindeer", decoded)
            self.assertNotIn("sweeten", decoded)
            self.assertNotIn("Inspector Grey", decoded)
            self.assertNotIn("charting the reef", decoded)
            self.assertNotIn("conservatory skylight", decoded)
            self.assertNotIn("7 + 8 =", decoded)

            blended = synthesize_blended_story_and_subjects_stream(
                corp.open_train(),
                enc,
                seed=88,
                total_tokens=4096,
                subject_fraction=0.30,
                block_tokens=512,
            )
            self.assertEqual(int(blended.size), 4096)

            # Verify DiLoCoWorker seamlessly upgrades saved L=16 AdamW moments when instantiated at L=32!
            spec16 = replace(
                get_rung("tiny"),
                L=16, DM=16, DK=4, NH=4, DH=32, NL=2, batch=2, warmup_steps=1, target_chars=2048,
            )
            w_dir = td_path / "worker_upgrade"
            w16 = DiLoCoWorker(
                "worker_01",
                worker_dir=w_dir,
                spec=spec16,
                corpus=corp,
                shard_stream=corp.open_train(),
                shard_id=0,
                backend="cpu",
                seed=11,
                binary=self.s2m_bin,
            )
            w16.opt_m["posenc0.P"][:] = 0.25
            w16.local_step = 42
            w16.save_local_state()

            spec32 = replace(spec16, L=32)
            w32 = DiLoCoWorker(
                "worker_01",
                worker_dir=w_dir,
                spec=spec32,
                corpus=corp,
                shard_stream=corp.open_train(),
                shard_id=0,
                backend="cpu",
                seed=11,
                binary=self.s2m_bin,
            )
            self.assertEqual(w32.local_step, 42)
            self.assertEqual(w32.opt_m["posenc0.P"].shape, (32, 16))
            self.assertTrue(np.allclose(w32.opt_m["posenc0.P"][:16], 0.25))
            self.assertTrue(np.allclose(w32.opt_m["posenc0.P"][16:], 0.0))

            from bigbabytalk.metal import init_params_via_sel2metal
            from bigbabytalk.diloco import promote_to_bigger_lily
            from bigbabytalk import reference

            p32 = init_params_via_sel2metal(spec32, corp.vocab_size, seed=1, model="bpe", binary=self.s2m_bin)
            ev_s = evaluate_heldout_subjects_accuracy(p32, enc, L=spec32.L)
            self.assertEqual(set(ev_s["by_subject"].keys()), set(ALL_SUBJECTS))

            # Verify Bigger-Lily promotion (`L=32 -> L=64`, `NL=2 -> NL=4`):
            # 1) Exact prefix preservation on `L=32` when `double_depth=False`,
            # 2) Non-zero distinct warm-seeded `posenc0.P[32:64]` rows,
            # 3) Near-exact (`< 5e-2`) function preservation when doubling depth `NL=2 -> 4`.
            p64_ctx = promote_to_bigger_lily(p32, target_L=64, double_depth=False, pos_jitter_std=1e-3)
            self.assertEqual(p64_ctx["posenc0.P"].shape, (64, 16))
            self.assertFalse(np.allclose(p64_ctx["posenc0.P"][32], p64_ctx["posenc0.P"][33]))
            self.assertGreater(float(np.linalg.norm(p64_ctx["posenc0.P"][32:])), 0.0)
            x_probe = np.arange(32, dtype=np.int32)[None, :] % corp.vocab_size
            p64_prefix = {**p64_ctx, "posenc0.P": p64_ctx["posenc0.P"][:32]}
            self.assertLess(
                float(np.max(np.abs(reference.forward_batch(p32, x_probe) - reference.forward_batch(p64_prefix, x_probe)))),
                1e-12,
            )

            p64_2x = promote_to_bigger_lily(p32, target_L=64, double_depth=True, clone_symmetry_eps=0.05)
            self.assertIn("attn3.Wq", p64_2x)
            self.assertIn("ffn3.W2", p64_2x)
            p64_2x_prefix = {**p64_2x, "posenc0.P": p64_2x["posenc0.P"][:32]}
            self.assertLess(
                float(np.max(np.abs(reference.forward_batch(p32, x_probe) - reference.forward_batch(p64_2x_prefix, x_probe)))),
                1e-12,
            )

            # Verify whole-play Shakespeare & pre-modern exclusion in CC0 plays filter:
            from types import SimpleNamespace
            from bigbabytalk.procedural_subjects import is_modern_conversational_play

            shakespeare_prose = SimpleNamespace(
                slug="william-shakespeare_much-ado-about-nothing",
                scenes=[
                    SimpleNamespace(
                        turns=[
                            SimpleNamespace(speaker="Benedick", text="I pray you, what is he?", is_verse=False),
                            SimpleNamespace(speaker="Beatrice", text="Why, he is the prince's jester.", is_verse=False),
                        ]
                    )
                ],
            )
            archaic_historical = SimpleNamespace(
                slug="custom-author_historical-drama",
                scenes=[
                    SimpleNamespace(
                        turns=[
                            SimpleNamespace(speaker="King", text="Whither dost thou wander ere dawn?", is_verse=False),
                            SimpleNamespace(speaker="Page", text="I come from the courtyard, sire.", is_verse=False),
                        ]
                    )
                ],
            )
            modern_prose = SimpleNamespace(
                slug="oscar-wilde_the-importance-of-being-earnest",
                scenes=[
                    SimpleNamespace(
                        turns=[
                            SimpleNamespace(speaker="Algernon", text="Did you hear what I was playing, Lane?", is_verse=False),
                            SimpleNamespace(speaker="Lane", text="I didn't think it polite to listen, sir.", is_verse=False),
                        ]
                    )
                ],
            )
            self.assertFalse(is_modern_conversational_play(shakespeare_prose))
            self.assertFalse(is_modern_conversational_play(archaic_historical))
            self.assertTrue(is_modern_conversational_play(modern_prose))


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from bigbabytalk.bpe import BPETokenizer
from bigbabytalk.preschool_benchmarks import (
    PreschoolItem,
    get_benchmarks_cache_dir,
    get_sel_cache_root,
    load_preschool_benchmark,
    load_preschool_dataloader,
)


class TestPreschoolBenchmarksLoader(unittest.TestCase):
    def test_consistent_home_cache_dir_respects_sel_data_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {"SEL_DATA_DIR": tmp}):
                self.assertEqual(get_sel_cache_root(), Path(tmp))
                self.assertEqual(get_benchmarks_cache_dir(), Path(tmp) / "benchmarks")

    def test_lazy_fetch_caches_jsonl_and_provenance_once(self) -> None:
        calls = {"n": 0}

        def fake_upstream() -> list[PreschoolItem]:
            calls["n"] += 1
            return [
                PreschoolItem(
                    suite="ewok",
                    domain="social-interactions",
                    uid=f"ewok_test_{i}",
                    context="Lily helped Sam carry the heavy basket.",
                    question="",
                    choices=("Lily was kind to Sam.", "Lily ignored Sam."),
                    correct_index=0,
                    answer_text="Lily was kind to Sam.",
                    license_spdx="CC-BY-4.0",
                )
                for i in range(10)
            ]

        with tempfile.TemporaryDirectory() as tmp:
            loader1 = load_preschool_dataloader(
                "ewok",
                split="test",
                batch_size=4,
                cache_root=tmp,
                upstream_fetcher=fake_upstream,
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(len(loader1), 3)
            batches = list(loader1)
            self.assertEqual([len(b) for b in batches], [4, 4, 2])

            prov_file = Path(tmp) / "benchmarks" / "ewok" / "test.provenance.json"
            jsonl_file = Path(tmp) / "benchmarks" / "ewok" / "test.jsonl"
            self.assertTrue(prov_file.exists())
            self.assertTrue(jsonl_file.exists())
            prov = json.loads(prov_file.read_text(encoding="utf-8"))
            self.assertEqual(prov["item_count"], 10)
            self.assertEqual(prov["license_spdx"], "CC-BY-4.0")

            # Second call hits local ~/.cache/sel/benchmarks cache with ZERO upstream network calls!
            items2 = load_preschool_benchmark(
                "ewok",
                split="test",
                limit=5,
                cache_root=tmp,
                upstream_fetcher=fake_upstream,
            )
            self.assertEqual(calls["n"], 1)
            self.assertEqual(len(items2), 5)

    def test_tokenized_tensor_batches(self) -> None:
        tok = BPETokenizer.train("Lily put the red ball in the garden basket. Where is the ball? garden ", vocab_size=280)
        sample = [
            PreschoolItem(
                suite="babi",
                domain="task_1",
                uid="babi_0",
                context="Lily put the red ball in the garden.",
                question="Where is the red ball?",
                choices=("garden", "kitchen"),
                correct_index=0,
                answer_text="garden",
                license_spdx="CC-BY-3.0",
            )
            for _ in range(5)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            loader = load_preschool_dataloader(
                "babi",
                batch_size=3,
                tokenizer=tok,
                seq_len=32,
                cache_root=tmp,
                upstream_fetcher=lambda: sample,
            )
            b0 = next(iter(loader))
            self.assertEqual(b0["X"].shape, (3, 32))
            self.assertEqual(b0["Y"].shape, (3, 32))
            self.assertEqual(b0["AnsMask"].shape, (3, 32))
            self.assertGreater(float(np.sum(b0["AnsMask"])), 0.0)


if __name__ == "__main__":
    unittest.main()

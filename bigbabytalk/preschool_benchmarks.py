"""Zero-redistribution Preschool & Early-Childhood Benchmark DataLoaders (`~/.cache/sel/benchmarks/`).

Fetches permissively licensed, non-distilled preschool and early-childhood evaluation suites on demand
and caches normalized JSONL + SHA-256 provenance manifests consistently under `$SEL_DATA_DIR/benchmarks/`
(defaulting to `~/.cache/sel/benchmarks/`, matching `standard_ebooks.py` and `instruct_corpora.py`):

  - `"ewok"` (`ewok-core/ewok-core-1.0`, `CC-BY-4.0`): 11 infant/preschool world-knowledge domains
    (physical relations, spatial relations, agent goals, social interactions, Theory of Mind).
    Note: EWoK's anti-contamination Terms of Use require gated HF access (`HF_TOKEN` or `huggingface-cli login`)
    and prohibit plain-text corpus redistribution in git—satisfied strictly by this local `~/.cache/sel/` loader.
  - `"babi"` (`Muennighoff/babi`, `CC-BY-3.0`): 20 preschool short-story Q&A tasks (object permanence,
    counting, yes/no, size comparison, positional reasoning, Sally-Anne false belief).
  - `"blimp"` (`nyu-mll/blimp`, `CC-BY-4.0`): Minimal-pair early grammar, agreement, & binding tests.
  - `"fairytale_qa"` (`GEM/FairytaleQA` auto-converted Parquet branch, `Apache-2.0`, zero remote code):
    Educator-authored Kindergarten+ children's story open-ended Q&A.
  - `"arc_easy"` (`allenai/ai2_arc` `ARC-Easy`, `CC-BY-SA-4.0`): 4-way multiple-choice early science Q&A.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import time
import urllib.request
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .bpe import BPETokenizer

PreschoolSuite = Literal["ewok", "babi", "blimp", "fairytale_qa", "arc_easy"]

VALID_PRESCHOOL_SUITES: Tuple[PreschoolSuite, ...] = (
    "ewok",
    "babi",
    "blimp",
    "fairytale_qa",
    "arc_easy",
)

SUITE_METADATA: Dict[str, Dict[str, str]] = {
    "ewok": {
        "repo_id": "ewok-core/ewok-core-1.0",
        "license_spdx": "CC-BY-4.0",
        "description": "Elements of World Knowledge (11 preschool cognitive & world-model domains)",
    },
    "babi": {
        "repo_id": "Muennighoff/babi",
        "license_spdx": "CC-BY-3.0",
        "description": "Facebook bAbI 20 Preschool Short-Story Q&A Tasks (Weston et al., 2015)",
    },
    "blimp": {
        "repo_id": "nyu-mll/blimp",
        "license_spdx": "CC-BY-4.0",
        "description": "Benchmark of Linguistic Minimal Pairs (core child grammar & binding)",
    },
    "fairytale_qa": {
        "repo_id": "GEM/FairytaleQA@refs/convert/parquet",
        "license_spdx": "Apache-2.0",
        "description": "FairytaleQA Kindergarten+ educator-written story comprehension Q&A",
    },
    "arc_easy": {
        "repo_id": "allenai/ai2_arc:ARC-Easy",
        "license_spdx": "CC-BY-SA-4.0",
        "description": "AI2 ARC-Easy 4-choice early elementary science & everyday reasoning",
    },
}

DEFAULT_BLIMP_CORE_PARADIGMS: Tuple[str, ...] = (
    "anaphor_gender_agreement",
    "anaphor_number_agreement",
    "determiner_noun_agreement_1",
    "irregular_past_participle_verbs",
    "principle_A_domain_1",
    "regular_plural_subject_verb_agreement_1",
    "wh_questions_object_gap",
)


def get_sel_cache_root(cache_root: str | Path | None = None) -> Path:
    """Return canonical `~/.cache/sel` root shared across all BigBabyTalk data loaders."""
    base = (
        Path(cache_root).expanduser()
        if cache_root is not None
        else Path(os.environ.get("SEL_DATA_DIR", str(Path.home() / ".cache" / "sel"))).expanduser()
    )
    base.mkdir(parents=True, exist_ok=True)
    return base


def get_benchmarks_cache_dir(cache_root: str | Path | None = None) -> Path:
    """Return `~/.cache/sel/benchmarks` directory for zero-redistribution evaluation caches."""
    bench_dir = get_sel_cache_root(cache_root) / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)
    return bench_dir


@dataclass(frozen=True)
class PreschoolItem:
    """Normalized item across multiple-choice, minimal-pair, and open-ended preschool Q&A tests."""

    suite: str
    domain: str
    uid: str
    context: str
    question: str
    choices: Tuple[str, ...]
    correct_index: int
    answer_text: str
    license_spdx: str

    def format_prompt(self) -> str:
        """Format natural-English prompt prefix for log-likelihood option scoring or open generation."""
        parts: List[str] = []
        if self.context.strip():
            parts.append(self.context.strip())
        if self.question.strip():
            parts.append(f"Question: {self.question.strip()}\nAnswer:")
        return "\n".join(parts).strip()

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["choices"] = list(self.choices)
        return d

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PreschoolItem":
        return cls(
            suite=str(raw["suite"]),
            domain=str(raw["domain"]),
            uid=str(raw["uid"]),
            context=str(raw.get("context", "")),
            question=str(raw.get("question", "")),
            choices=tuple(str(c) for c in raw.get("choices", ())),
            correct_index=int(raw.get("correct_index", -1)),
            answer_text=str(raw.get("answer_text", "")),
            license_spdx=str(raw.get("license_spdx", "")),
        )


def _write_cached_jsonl(
    jsonl_path: Path,
    items: Sequence[PreschoolItem],
    *,
    suite: str,
    split: str,
) -> None:
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = jsonl_path.with_suffix(".jsonl.tmp")
    h = hashlib.sha256()
    with tmp_path.open("w", encoding="utf-8") as fh:
        for it in items:
            line = json.dumps(it.to_dict(), ensure_ascii=False) + "\n"
            h.update(line.encode("utf-8"))
            fh.write(line)
    tmp_path.replace(jsonl_path)

    meta = SUITE_METADATA.get(suite, {})
    prov_path = jsonl_path.with_suffix(".provenance.json")
    prov = {
        "suite": suite,
        "split": split,
        "upstream_repo": meta.get("repo_id", suite),
        "license_spdx": meta.get("license_spdx", "UNKNOWN"),
        "item_count": len(items),
        "sha256": h.hexdigest(),
        "cached_at_unix": int(time.time()),
        "cache_file": str(jsonl_path),
    }
    prov_path.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")


def _read_cached_jsonl(jsonl_path: Path) -> List[PreschoolItem]:
    items: List[PreschoolItem] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                items.append(PreschoolItem.from_dict(json.loads(s)))
    return items


def _fetch_upstream_items(
    suite: PreschoolSuite,
    *,
    split: str,
    hf_cache_dir: Path,
    hf_token: str | bool | None = None,
    blimp_paradigms: Sequence[str] | None = None,
) -> List[PreschoolItem]:
    import datasets  # lazy import so core package works even in minimal environments

    hf_cache_dir.mkdir(parents=True, exist_ok=True)
    lic = SUITE_METADATA[suite]["license_spdx"]
    out: List[PreschoolItem] = []

    if suite == "ewok":
        tok: str | bool | None = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or True
        try:
            ds_dict = datasets.load_dataset(
                "ewok-core/ewok-core-1.0",
                cache_dir=str(hf_cache_dir),
                token=tok,
            )
        except Exception as exc:
            raise PermissionError(
                "EWoK ('ewok-core/ewok-core-1.0', CC-BY-4.0) is gated on Hugging Face to prevent plain-text "
                "web scraping. Accept the license once at https://huggingface.co/datasets/ewok-core/ewok-core-1.0 "
                "and set HF_TOKEN (or run `huggingface-cli login`); items will then cache automatically under "
                f"{hf_cache_dir.parent}."
            ) from exc
        sp_key = split if split in ds_dict else next(iter(ds_dict.keys()))
        for idx, row in enumerate(ds_dict[sp_key]):
            ctx1 = str(row.get("Context1", "")).strip()
            t1 = str(row.get("Target1", "")).strip()
            t2 = str(row.get("Target2", "")).strip()
            dom = str(row.get("Domain", "world-knowledge")).strip()
            if not (ctx1 and t1 and t2):
                continue
            # Deterministic fair 50/50 choice slot assignment so index 0 isn't always right
            flip = (idx % 2 == 1)
            choices = (t2, t1) if flip else (t1, t2)
            corr = 1 if flip else 0
            out.append(
                PreschoolItem(
                    suite="ewok",
                    domain=dom,
                    uid=f"ewok_{sp_key}_{idx}",
                    context=ctx1,
                    question="",
                    choices=choices,
                    correct_index=corr,
                    answer_text=t1,
                    license_spdx=lic,
                )
            )
        return out

    if suite == "babi":
        sp_norm = "test" if split in ("test", "val", "validation") else "train"
        ds = datasets.load_dataset("Muennighoff/babi", split=sp_norm, cache_dir=str(hf_cache_dir))
        # Collect per-task vocabulary of ground-truth answers to build clean closed-set choices too
        by_task_answers: Dict[str, List[str]] = {}
        rows_raw: List[Dict[str, Any]] = []
        for row in ds:
            ans = str(row.get("answer", "")).strip()
            tsk = f"task_{row.get('task', '1')}"
            if ans:
                by_task_answers.setdefault(tsk, [])
                if ans not in by_task_answers[tsk]:
                    by_task_answers[tsk].append(ans)
                rows_raw.append({"passage": str(row.get("passage", "")).strip(), "question": str(row.get("question", "")).strip(), "answer": ans, "task": tsk})
        for idx, r in enumerate(rows_raw):
            rng = random.Random(f"babi_mc:{idx}:{r['answer']}")
            pool = [a for a in by_task_answers.get(r["task"], []) if a != r["answer"]]
            distractors = rng.sample(pool, min(3, len(pool)))
            cands = [r["answer"], *distractors]
            rng.shuffle(cands)
            out.append(
                PreschoolItem(
                    suite="babi",
                    domain=r["task"],
                    uid=f"babi_{sp_norm}_{idx}",
                    context=r["passage"],
                    question=r["question"],
                    choices=tuple(cands),
                    correct_index=cands.index(r["answer"]),
                    answer_text=r["answer"],
                    license_spdx=lic,
                )
            )
        return out

    if suite == "blimp":
        paradigms = tuple(blimp_paradigms or DEFAULT_BLIMP_CORE_PARADIGMS)
        for p_name in paradigms:
            ds = datasets.load_dataset("nyu-mll/blimp", p_name, split="train", cache_dir=str(hf_cache_dir))
            for idx, row in enumerate(ds):
                good = str(row.get("sentence_good", "")).strip()
                bad = str(row.get("sentence_bad", "")).strip()
                if not (good and bad):
                    continue
                flip = (idx % 2 == 1)
                choices = (bad, good) if flip else (good, bad)
                corr = 1 if flip else 0
                out.append(
                    PreschoolItem(
                        suite="blimp",
                        domain=p_name,
                        uid=f"blimp_{p_name}_{idx}",
                        context="",
                        question="",
                        choices=choices,
                        correct_index=corr,
                        answer_text=good,
                        license_spdx=lic,
                    )
                )
        return out

    if suite == "fairytale_qa":
        sp_map = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
        sp_norm = sp_map.get(split, "test")
        parquet_glob = f"hf://datasets/GEM/FairytaleQA@refs/convert/parquet/default/{sp_norm}/*.parquet"
        ds = datasets.load_dataset("parquet", data_files={sp_norm: parquet_glob}, split=sp_norm, cache_dir=str(hf_cache_dir))
        for idx, row in enumerate(ds):
            ctx = str(row.get("content") or row.get("story_section") or "").strip()
            q = str(row.get("question") or "").strip()
            ans_raw = row.get("answer") or row.get("target") or ""
            if isinstance(ans_raw, list):
                ans = str(ans_raw[0] if ans_raw else "").strip()
            else:
                ans = str(ans_raw).strip()
            attr = str(row.get("attribute") or row.get("ex_or_im") or "story_qa").strip()
            if not (ctx and q and ans):
                continue
            out.append(
                PreschoolItem(
                    suite="fairytale_qa",
                    domain=attr,
                    uid=f"fairytale_{sp_norm}_{idx}",
                    context=ctx,
                    question=q,
                    choices=(),
                    correct_index=-1,
                    answer_text=ans,
                    license_spdx=lic,
                )
            )
        return out

    if suite == "arc_easy":
        sp_map = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
        sp_norm = sp_map.get(split, "test")
        ds = datasets.load_dataset("allenai/ai2_arc", "ARC-Easy", split=sp_norm, cache_dir=str(hf_cache_dir))
        for idx, row in enumerate(ds):
            q = str(row.get("question", "")).strip()
            ch_dict = row.get("choices") or {}
            texts = [str(t).strip() for t in (ch_dict.get("text") or [])]
            labels = [str(l).strip() for l in (ch_dict.get("label") or [])]
            ans_key = str(row.get("answerKey", "")).strip()
            if not (q and texts and ans_key in labels):
                continue
            c_idx = labels.index(ans_key)
            out.append(
                PreschoolItem(
                    suite="arc_easy",
                    domain="early_science",
                    uid=str(row.get("id") or f"arc_easy_{sp_norm}_{idx}"),
                    context="",
                    question=q,
                    choices=tuple(texts),
                    correct_index=c_idx,
                    answer_text=texts[c_idx],
                    license_spdx=lic,
                )
            )
        return out

    raise ValueError(f"Unknown preschool benchmark suite {suite!r}; expected one of {VALID_PRESCHOOL_SUITES}")


def load_preschool_benchmark(
    suite: PreschoolSuite = "babi",
    *,
    split: str = "test",
    domain: str | None = None,
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 0,
    cache_root: str | Path | None = None,
    force_refresh: bool = False,
    hf_token: str | bool | None = None,
    upstream_fetcher: Optional[Callable[[], List[PreschoolItem]]] = None,
) -> List[PreschoolItem]:
    """Load `suite` from `~/.cache/sel/benchmarks/<suite>/<split>.jsonl` (fetching on first call only)."""
    if suite not in VALID_PRESCHOOL_SUITES:
        raise ValueError(f"Unknown suite {suite!r}; choose from {VALID_PRESCHOOL_SUITES}")
    bench_dir = get_benchmarks_cache_dir(cache_root)
    cache_jsonl = bench_dir / suite / f"{split}.jsonl"

    if cache_jsonl.exists() and not force_refresh:
        items = _read_cached_jsonl(cache_jsonl)
    else:
        if upstream_fetcher is not None:
            items = list(upstream_fetcher())
        else:
            items = _fetch_upstream_items(
                suite,
                split=split,
                hf_cache_dir=bench_dir / "hf_cache",
                hf_token=hf_token,
            )
        _write_cached_jsonl(cache_jsonl, items, suite=suite, split=split)

    if domain:
        dom_low = domain.strip().lower()
        items = [it for it in items if dom_low in it.domain.lower()]
    if shuffle:
        rng = random.Random(seed)
        items = list(items)
        rng.shuffle(items)
    if limit is not None and limit >= 0:
        items = items[: int(limit)]
    return items


class PreschoolDataLoader:
    """Batch-iterating Python DataLoader over cached `PreschoolItem`s (or tokenized `(X, Y, AnsMask)` arrays)."""

    def __init__(
        self,
        items: Sequence[PreschoolItem],
        *,
        batch_size: int = 16,
        shuffle: bool = False,
        seed: int = 0,
        tokenizer: BPETokenizer | None = None,
        seq_len: int = 256,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.items: List[PreschoolItem] = list(items)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.tokenizer = tokenizer
        self.seq_len = int(seq_len)
        self._epoch = 0

    def __len__(self) -> int:
        if not self.items:
            return 0
        return (len(self.items) + self.batch_size - 1) // self.batch_size

    def _encode_batch_tensors(
        self, batch: Sequence[PreschoolItem]
    ) -> Dict[str, Any]:
        assert self.tokenizer is not None
        tok = self.tokenizer
        L = self.seq_len
        n = len(batch)
        X = np.zeros((n, L), dtype=np.int32)
        Y = np.zeros((n, L), dtype=np.int32)
        AnsMask = np.zeros((n, L), dtype=np.float32)
        for row_i, it in enumerate(batch):
            prefix_str = it.format_prompt()
            p_ids = list(tok.encode(prefix_str + " ")) if prefix_str else []
            a_ids = list(tok.encode(it.answer_text)) or [0]
            full = (p_ids + a_ids)[-(L + 1) :]
            if len(full) < 2:
                full = [0, a_ids[0]]
            ans_tok_cnt = min(len(a_ids), len(full) - 1)
            x_seq = full[:-1]
            y_seq = full[1:]
            pad = L - len(x_seq)
            X[row_i, pad:] = np.asarray(x_seq, dtype=np.int32)
            Y[row_i, pad:] = np.asarray(y_seq, dtype=np.int32)
            AnsMask[row_i, L - ans_tok_cnt :] = 1.0
        return {"X": X, "Y": Y, "AnsMask": AnsMask, "items": list(batch)}

    def __iter__(self) -> Iterator[ Any ]:
        order = list(self.items)
        if self.shuffle:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(order)
            self._epoch += 1
        for start in range(0, len(order), self.batch_size):
            chunk = order[start : start + self.batch_size]
            if self.tokenizer is not None:
                yield self._encode_batch_tensors(chunk)
            else:
                yield chunk


def load_preschool_dataloader(
    suite: PreschoolSuite = "babi",
    *,
    split: str = "test",
    batch_size: int = 16,
    domain: str | None = None,
    limit: int | None = None,
    shuffle: bool = False,
    seed: int = 0,
    tokenizer: BPETokenizer | None = None,
    seq_len: int = 256,
    cache_root: str | Path | None = None,
    hf_token: str | bool | None = None,
    upstream_fetcher: Optional[Callable[[], List[PreschoolItem]]] = None,
) -> PreschoolDataLoader:
    """One-call Python DataLoader backed consistently by `~/.cache/sel/benchmarks/` (zero git corpus files)."""
    items = load_preschool_benchmark(
        suite,
        split=split,
        domain=domain,
        limit=limit,
        shuffle=False,
        seed=seed,
        cache_root=cache_root,
        hf_token=hf_token,
        upstream_fetcher=upstream_fetcher,
    )
    return PreschoolDataLoader(
        items,
        batch_size=batch_size,
        shuffle=shuffle,
        seed=seed,
        tokenizer=tokenizer,
        seq_len=seq_len,
    )


def evaluate_preschool_on_kindera(
    suite: PreschoolSuite = "babi",
    *,
    limit: int = 24,
    domain: str | None = None,
    server_url: str = "http://127.0.0.1:8421/v1",
    cache_root: str | Path | None = None,
) -> Dict[str, Any]:
    """Evaluate live Kindera server (`Biggest-Lily` / `Bigger-Lily`) on `suite` via `/v1/score_options` or chat."""
    items = load_preschool_benchmark(suite, split="test", domain=domain, limit=limit, shuffle=True, seed=42, cache_root=cache_root)
    base = server_url.rstrip("/")
    correct = 0
    total = 0
    by_domain: Dict[str, List[int]] = {}

    for it in items:
        total += 1
        hit = 0
        if it.choices and it.correct_index >= 0:
            req = urllib.request.Request(
                f"{base}/score_options",
                data=json.dumps({"prompt": it.format_prompt(), "options": list(it.choices)}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = json.loads(urllib.request.urlopen(req, timeout=10.0).read().decode("utf-8"))
            hit = int(int(resp.get("best_index", -99)) == it.correct_index)
        else:
            req = urllib.request.Request(
                f"{base}/chat/completions",
                data=json.dumps(
                    {
                        "model": "biggest-lily-943m",
                        "stream": False,
                        "temperature": 0.15,
                        "max_tokens": 24,
                        "messages": [{"role": "user", "content": f"{it.context}\n\n{it.question}"}],
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            resp = json.loads(urllib.request.urlopen(req, timeout=10.0).read().decode("utf-8"))
            gen = str((resp.get("choices") or [{}])[0].get("message", {}).get("content", "")).lower()
            ans_toks = [w for w in it.answer_text.lower().split() if len(w) >= 3] or [it.answer_text.lower()]
            hit = int(any(w in gen for w in ans_toks))
        correct += hit
        by_domain.setdefault(it.domain, [0, 0])
        by_domain[it.domain][0] += hit
        by_domain[it.domain][1] += 1

    return {
        "suite": suite,
        "evaluated": total,
        "correct": correct,
        "accuracy": round(correct / max(1, total), 4),
        "by_domain": {k: {"correct": v[0], "total": v[1], "acc": round(v[0] / max(1, v[1]), 4)} for k, v in by_domain.items()},
        "cache_dir": str(get_benchmarks_cache_dir(cache_root) / suite),
    }

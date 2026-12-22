"""License-audited, 100%-human-authored reasoning, Q&A, and explanatory corpora.

Why datasets like `allenai/soda` and `HuggingFaceTB/smol-smoltalk` are NOT used here:
  - `allenai/soda` (arXiv:2212.10465) was distilled from OpenAI `text-davinci-002`/`003`,
    carrying OpenAI API Terms-of-Use restrictions on training competing models.
  - `HuggingFaceTB/smoltalk` / `smol-smoltalk` combines `Llama-3.1-405B-Instruct`
    Magpie outputs (subject to Meta's Llama 3.1 Community License derivative-naming
    and notice terms) with `OpenHermes-2.5` (which contains GPT-4 outputs).

Instead, this module streams strictly human-written datasets directly into the
user's local `~/.cache/sel/` directory using only the Python standard library
(`urllib.request`, `gzip`, `bz2`, `json`, `xml.etree.ElementTree` — zero
`pyarrow` or `datasets` required, and zero third-party data redistributed in git):

  1. `oasst2` (Strictly `Apache-2.0` ONLY — zero ShareAlike, zero LLM distillation):
     - Source: `OpenAssistant/oasst2` (`2023-11-05_oasst2_ready.trees.jsonl.gz`)
     - 100% human-crowdsourced multi-turn conversation, Q&A, and reasoning trees
       (`synthetic == False`, `deleted == False`, `lang == 'en'`), split at the
       conversation-tree root so zero shared prefixes cross `train`/`val`/`test`.

  2. `simplewiki` (alias `instruct`; `CC-BY-SA-4.0` + `CC-BY-SA-3.0` + `Apache-2.0`,
     100% human-written explanatory prose + grounded reading-comprehension & chat SFT):
     - Phase 1 pretraining: Simple English Wikipedia (`simplewiki-latest-pages-articles.xml.bz2`,
       `CC-BY-SA-4.0`) plain-English explanatory articles + human dialogues.
     - Phase 2 SFT cooldown: `OpenAssistant/oasst2` (`Apache-2.0`) top-ranked
       English multi-turn dialogues + `databricks/databricks-dolly-15k`
       (`CC-BY-SA-3.0`, SHA-256 verified, 15,011 human-authored open/closed Q&A,
       reading-comprehension context inference, classification, and summarization
       pairs).
"""
from __future__ import annotations

from dataclasses import dataclass
import bz2
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET

from .corpus import normalize_text

OASST2_COMMIT = "b8629eed195d35d766bd4b3a58a8013eadefb0cb"
OASST2_FILENAME = "2023-11-05_oasst2_ready.trees.jsonl.gz"
OASST2_URL = (
    f"https://huggingface.co/datasets/OpenAssistant/oasst2/resolve/"
    f"{OASST2_COMMIT}/{OASST2_FILENAME}"
)

DOLLY_FILENAME = "databricks-dolly-15k.jsonl"
DOLLY_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    "d72c16e4647a4f3b9c578c766a44247652e77656/databricks-dolly-15k.jsonl"
)
DOLLY_MAIN_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/"
    "main/databricks-dolly-15k.jsonl"
)
DOLLY_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"

SIMPLEWIKI_FILENAME = "simplewiki-latest-pages-articles.xml.bz2"
SIMPLEWIKI_URL = (
    "https://dumps.wikimedia.org/simplewiki/latest/"
    "simplewiki-latest-pages-articles.xml.bz2"
)

INSTRUCT_LICENSE_SPECS: dict[str, dict] = {
    "oasst2": {
        "tier": "oasst2",
        "license": "Apache-2.0",
        "share_alike": False,
        "human_authored": True,
        "llm_distilled": False,
        "attribution": "LAION OpenAssistant Conversations Dataset (OASST2), licensed under Apache-2.0.",
        "urls": [
            "https://huggingface.co/datasets/OpenAssistant/oasst2",
        ],
        "summary": "OpenAssistant OASST2 human-authored English multi-turn reasoning & Q&A trees (Apache-2.0)",
    },
    "simplewiki": {
        "tier": "simplewiki",
        "license": "CC-BY-SA-4.0 AND CC-BY-SA-3.0 AND Apache-2.0",
        "share_alike": True,
        "human_authored": True,
        "llm_distilled": False,
        "attribution": (
            "Simple English Wikipedia contributors (CC-BY-SA-4.0 / GFDL), "
            "Databricks Dolly-15k (CC-BY-SA-3.0, Copyright 2023 Databricks, Inc.), "
            "and LAION OpenAssistant OASST2 (Apache-2.0)."
        ),
        "urls": [
            "https://dumps.wikimedia.org/simplewiki/latest/",
            "https://huggingface.co/datasets/databricks/databricks-dolly-15k",
            "https://huggingface.co/datasets/OpenAssistant/oasst2",
        ],
        "summary": (
            "Simple English Wikipedia explanatory articles (CC-BY-SA-4.0) + "
            "OASST2 (Apache-2.0) & Dolly-15k (CC-BY-SA-3.0) human Q&A/inference SFT"
        ),
    },
    "standard_ebooks": {
        "tier": "standard_ebooks",
        "license": "CC0-1.0",
        "share_alike": False,
        "human_authored": True,
        "llm_distilled": False,
        "attribution": (
            "Standard Ebooks Drama Collection — US Public Domain plays with transcriptions "
            "and markup dedicated to the worldwide public domain under CC0 1.0 Universal."
        ),
        "urls": [
            "https://standardebooks.org/subjects/drama",
            "https://github.com/standardebooks",
        ],
        "summary": (
            "Standard Ebooks CC0 1.0 public-domain prose play dialogues "
            "(stage directions & z3998:verse stanzas stripped)"
        ),
    },
    "standard_ebooks_all": {
        "tier": "standard_ebooks_all",
        "license": "CC0-1.0",
        "share_alike": False,
        "human_authored": True,
        "llm_distilled": False,
        "attribution": (
            "Standard Ebooks Drama Collection — US Public Domain plays with transcriptions "
            "and markup dedicated to the worldwide public domain under CC0 1.0 Universal."
        ),
        "urls": [
            "https://standardebooks.org/subjects/drama",
            "https://github.com/standardebooks",
        ],
        "summary": (
            "Standard Ebooks CC0 1.0 public-domain play dialogues "
            "(both prose & z3998:verse dramatic speeches, stage directions stripped)"
        ),
    },
}

CHAT_END_TAG = "<|end|>"

_USER_AGENT = "bigbabytalk/0.1 (Selection Calculus license-clean dataset loader)"
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_TAG_RE = re.compile(r"<ref\b[^>/]*>.*?</ref>|<ref\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_WIKI_FILE_CAT_RE = re.compile(
    r"\[\[(?:File|Image|Category|Media|[a-z]{2,3}(?:-[a-z]+)?):[^\]]*\]\]",
    re.IGNORECASE,
)
_WIKI_PIPED_LINK_RE = re.compile(r"\[\[([^|\]]+)\|([^\]]+)\]\]")
_WIKI_PLAIN_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_EXT_NAMED_LINK_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
_EXT_BARE_LINK_RE = re.compile(r"\[?https?://[^\s\]]+\]?")
_HEADING_RE = re.compile(r"^={2,6}\s*(.+?)\s*={2,6}\s*$", re.MULTILINE)
_DISAMBIG_RE = re.compile(r"\{\{\s*(?:disambig|disambiguation|dab|hndis)\b", re.IGNORECASE)
_FOOTER_HEADING_RE = re.compile(
    r"\n==+\s*(?:References|Related pages|Other websites|Sources|Notes|Further reading)\s*==+.*",
    re.IGNORECASE | re.DOTALL,
)


def is_instruct_corpus_tier(tier: str) -> bool:
    key = (tier or "").strip().lower()
    return key in (
        "oasst2",
        "simplewiki",
        "instruct",
        "standard_ebooks",
        "plays",
        "drama",
        "standard_ebooks_all",
        "plays_all",
    )


def canonical_instruct_tier(tier: str) -> str:
    key = (tier or "").strip().lower()
    if key == "instruct":
        return "simplewiki"
    if key in ("plays", "drama"):
        return "standard_ebooks"
    if key == "plays_all":
        return "standard_ebooks_all"
    if key not in INSTRUCT_LICENSE_SPECS:
        raise ValueError(
            f"Unknown instruct corpus tier {tier!r}; expected 'oasst2', 'simplewiki', "
            f"'standard_ebooks' ('plays'), or 'standard_ebooks_all' ('plays_all')"
        )
    return key


def print_license_banner(tier: str) -> dict:
    key = canonical_instruct_tier(tier)
    spec = INSTRUCT_LICENSE_SPECS[key]
    print(
        f"[license] corpus={key} | license={spec['license']} | "
        f"human_authored={spec['human_authored']} | llm_distilled={spec['llm_distilled']}",
        flush=True,
    )
    print(f"[license] attribution: {spec['attribution']}", flush=True)
    if spec["share_alike"]:
        print(
            "[license] note: includes CC-BY-SA human data; if sharing adapted datasets/derivatives, "
            "preserve attribution & ShareAlike terms (use --corpus oasst2 for strictly Apache-2.0 only).",
            flush=True,
        )
    return dict(spec)


def _download_file(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    fallback_url: str | None = None,
    max_download_bytes: int | None = None,
) -> Path:
    dest = Path(dest).expanduser()
    if dest.exists() and dest.stat().st_size > 32:
        if expected_sha256 is None:
            return dest
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        if digest == expected_sha256:
            return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = dest.with_suffix(dest.suffix + ".part")
    urls = [url] + ([fallback_url] if fallback_url else [])
    last_err: Exception | None = None

    for try_url in urls:
        try:
            headers = {"User-Agent": _USER_AGENT}
            if max_download_bytes is not None and max_download_bytes > 0:
                headers["Range"] = f"bytes=0-{int(max_download_bytes) - 1}"
            req = urllib.request.Request(try_url, headers=headers)
            hasher = hashlib.sha256()
            downloaded = 0
            last_log = 0.0
            t0 = time.time()
            print(f"[corpus] downloading {try_url} -> {dest}", flush=True)
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp_p, "wb") as out_f:
                total_hdr = int(resp.headers.get("Content-Length") or 0)
                if max_download_bytes is not None and total_hdr > 0:
                    total_hdr = min(total_hdr, int(max_download_bytes))
                while True:
                    if max_download_bytes is not None and downloaded >= max_download_bytes:
                        break
                    want = (
                        512 * 1024
                        if max_download_bytes is None
                        else min(512 * 1024, int(max_download_bytes) - downloaded)
                    )
                    chunk = resp.read(want)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_log >= 1.5:
                        mb_s = (downloaded / 1e6) / max(1e-3, now - t0)
                        if total_hdr > 0:
                            pct = 100.0 * downloaded / total_hdr
                            print(
                                f"         {downloaded / 1e6:6.1f} / {total_hdr / 1e6:.1f} MB ({pct:4.1f}%, {mb_s:.1f} MB/s)",
                                flush=True,
                            )
                        else:
                            print(f"         {downloaded / 1e6:6.1f} MB ({mb_s:.1f} MB/s)", flush=True)
                        last_log = now

            if expected_sha256 is not None and max_download_bytes is None:
                digest = hasher.hexdigest()
                if digest != expected_sha256:
                    tmp_p.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch on {dest.name}: expected {expected_sha256}, got {digest}"
                    )
            os.replace(tmp_p, dest)
            return dest
        except Exception as exc:  # pragma: no cover - fallback URL retry
            last_err = exc
            tmp_p.unlink(missing_ok=True)

    assert last_err is not None
    raise last_err


def _sanitize_turn_text(raw: str) -> str:
    txt = normalize_text(raw or "")
    txt = txt.replace(CHAT_END_TAG, " ")
    # Collapse single-turn whitespace cleanly while keeping sentence punctuation intact
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines()]
    lines = [ln for ln in lines if ln]
    joined = " ".join(lines)
    # Prevent turn-marker injection inside body text
    joined = joined.replace("User:", "User -").replace("Baby:", "Baby -")
    return joined.strip()


# ------------------------------------------------------------------ 1. OpenAssistant OASST2 (Apache-2.0, 100% human)

@dataclass(frozen=True)
class OASST2TreeBundle:
    tree_id: str
    primary_dialogue: str
    extra_dialogues: tuple[str, ...]


def _valid_oasst_node(node: dict, *, lang: str = "en") -> bool:
    if not isinstance(node, dict):
        return False
    if node.get("deleted") or node.get("synthetic") or node.get("spam"):
        return False
    if node.get("review_result") is False:
        return False
    if lang and node.get("lang") != lang:
        return False
    txt = (node.get("text") or "").strip()
    return len(txt) >= 2


def _extract_oasst_paths(
    prompt_node: dict,
    *,
    lang: str = "en",
    max_branches_per_tree: int = 2,
) -> list[tuple[bool, list[tuple[str, str]]]]:
    """Extract `(is_top_ranked, [(role, clean_text), ...])` multi-turn threads from one OASST2 tree."""
    if not _valid_oasst_node(prompt_node, lang=lang):
        return []
    if prompt_node.get("role") != "prompter":
        return []

    p_txt = _sanitize_turn_text(prompt_node.get("text", ""))
    if len(p_txt) < 2:
        return []

    collected: list[tuple[bool, list[tuple[str, str]]]] = []

    def _walk(curr_node: dict, prefix: list[tuple[str, str]], is_primary: bool) -> None:
        if len(collected) >= max_branches_per_tree:
            return
        replies = [r for r in (curr_node.get("replies") or []) if _valid_oasst_node(r, lang=lang)]
        role_now = curr_node.get("role")
        expected_next = "assistant" if role_now == "prompter" else "prompter"
        replies = [r for r in replies if r.get("role") == expected_next]
        replies.sort(
            key=lambda r: (
                0 if r.get("rank") is not None else 1,
                int(r.get("rank")) if r.get("rank") is not None else 99,
            )
        )

        if not replies:
            # Save completed dialogue only if it ends on an assistant reply
            if len(prefix) >= 2 and prefix[-1][0] == "assistant":
                collected.append((is_primary, list(prefix)))
            return

        branch_cap = 2 if (expected_next == "assistant" and is_primary) else 1
        wrote_any = False
        for b_i, rep in enumerate(replies[:branch_cap]):
            r_txt = _sanitize_turn_text(rep.get("text", ""))
            if len(r_txt) < 2:
                continue
            wrote_any = True
            next_primary = is_primary and (b_i == 0)
            _walk(rep, prefix + [(expected_next, r_txt)], next_primary)
            if len(collected) >= max_branches_per_tree:
                break

        if not wrote_any and len(prefix) >= 2 and prefix[-1][0] == "assistant":
            collected.append((is_primary, list(prefix)))

    _walk(prompt_node, [("prompter", p_txt)], True)
    return collected


def _format_dialogue_turns(turns: list[tuple[str, str]]) -> str:
    lines: list[str] = []
    for role, txt in turns:
        tag = "User" if role == "prompter" else "Baby"
        lines.append(f"{tag}: {txt}")
    lines.append(CHAT_END_TAG)
    return "\n".join(lines)


def parse_oasst2_trees_gz(gz_path: Path, *, lang: str = "en") -> list[OASST2TreeBundle]:
    """Parse an OASST2 `.trees.jsonl.gz` archive into tree-grouped English dialogues."""
    bundles: list[OASST2TreeBundle] = []
    opener = gzip.open if str(gz_path).endswith(".gz") else open
    with opener(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            tree_id = str(obj.get("message_tree_id") or "")
            prompt = obj.get("prompt")
            if not isinstance(prompt, dict):
                continue
            paths = _extract_oasst_paths(prompt, lang=lang, max_branches_per_tree=2)
            if not paths:
                continue
            formatted = [(is_prim, _format_dialogue_turns(t)) for is_prim, t in paths]
            prim = next((d for is_p, d in formatted if is_p), formatted[0][1])
            extras = tuple(d for _, d in formatted if d != prim)
            bundles.append(
                OASST2TreeBundle(
                    tree_id=tree_id,
                    primary_dialogue=prim,
                    extra_dialogues=extras,
                )
            )
    return bundles


# ------------------------------------------------------------------ 2. Databricks Dolly-15k (CC-BY-SA-3.0, 100% human)

def parse_dolly_jsonl(jsonl_path: Path) -> list[str]:
    """Parse human-authored `databricks-dolly-15k.jsonl` rows into `User:` / `Baby:` dialogues,
    preserving reading-comprehension `context` passages for grounded deductive inference.
    """
    blocks: list[str] = []
    with open(jsonl_path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            instr = _sanitize_turn_text(obj.get("instruction", ""))
            ctx = _sanitize_turn_text(obj.get("context", ""))
            resp = _sanitize_turn_text(obj.get("response", ""))
            if len(instr) < 3 or len(resp) < 2:
                continue
            if ctx:
                # Cap overly long context passages so prompt + answer fit inside small-model L=192..256 windows
                if len(ctx) > 900:
                    cut = ctx.rfind(". ", 0, 900)
                    ctx = ctx[: cut + 1] if cut >= 200 else ctx[:900]
                user_turn = f"Context: {ctx} Question: {instr}"
            else:
                user_turn = instr
            blocks.append(f"User: {user_turn}\nBaby: {resp}\n{CHAT_END_TAG}")
    return blocks


# ------------------------------------------------------------------ 3. Simple English Wikipedia (.xml.bz2, CC-BY-SA-4.0, 100% human)

def _strip_nested_braces(text: str, open_tok: str, close_tok: str) -> str:
    """Linear-time removal of nested `{{...}}` templates or `{|...|}` wiki tables."""
    if open_tok not in text:
        return text
    out: list[str] = []
    depth = 0
    i = 0
    n = len(text)
    olen = len(open_tok)
    clen = len(close_tok)
    while i < n:
        if text.startswith(open_tok, i):
            depth += 1
            i += olen
        elif depth > 0 and text.startswith(close_tok, i):
            depth -= 1
            i += clen
        else:
            if depth == 0:
                out.append(text[i])
            i += 1
    return "".join(out)


def clean_simplewiki_wikitext(title: str, raw_wikitext: str) -> str | None:
    """Convert raw MediaWiki article text to clean plain-English explanatory prose."""
    if not raw_wikitext or _DISAMBIG_RE.search(raw_wikitext):
        return None
    if raw_wikitext.lstrip().lower().startswith("#redirect"):
        return None

    txt = _HTML_COMMENT_RE.sub(" ", raw_wikitext)
    txt = _FOOTER_HEADING_RE.sub("", txt)
    txt = _REF_TAG_RE.sub(" ", txt)
    txt = _strip_nested_braces(txt, "{|", "|}")
    txt = _strip_nested_braces(txt, "{{", "}}")
    txt = _WIKI_FILE_CAT_RE.sub(" ", txt)
    txt = _WIKI_PIPED_LINK_RE.sub(r"\2", txt)
    txt = _WIKI_PLAIN_LINK_RE.sub(r"\1", txt)
    txt = _EXT_NAMED_LINK_RE.sub(r"\1", txt)
    txt = _EXT_BARE_LINK_RE.sub(" ", txt)
    txt = _HTML_TAG_RE.sub(" ", txt)
    txt = txt.replace("'''", "").replace("''", "")
    txt = _HEADING_RE.sub(r"\n\1.\n", txt)

    paras: list[str] = []
    for raw_ln in txt.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith(("|", "!", "{", "}", "__")):
            continue
        if ln.startswith(("*", "#", ":", ";")):
            ln = ln.lstrip("*#:; ").strip()
        ln = re.sub(r"\(\s*[;,:\s]*\)", "", ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        if len(ln) >= 20:
            paras.append(ln)

    body = normalize_text("\n".join(paras)).strip()
    if len(body) < 180:
        return None
    clean_title = normalize_text(title).strip()
    return f"{clean_title}\n{body}"


def iter_simplewiki_articles_bz2(
    bz2_path: Path,
    *,
    max_text_bytes: int | None = None,
):
    """Stream cleaned plain-English articles from `simplewiki-*.xml.bz2` in O(1) RAM."""
    emitted_bytes = 0
    opener = bz2.open if str(bz2_path).endswith(".bz2") else open
    try:
        with opener(bz2_path, "rb") as fh:
            for _, elem in ET.iterparse(fh, events=("end",)):
                tag = elem.tag.rsplit("}", 1)[-1]
                if tag != "page":
                    continue
                ns_el = elem.find("./{*}ns")
                redirect_el = elem.find("./{*}redirect")
                title_el = elem.find("./{*}title")
                text_el = elem.find("./{*}revision/{*}text")

                ns_val = (ns_el.text or "").strip() if ns_el is not None else "0"
                title_val = (title_el.text or "").strip() if title_el is not None else ""
                raw_val = (text_el.text or "") if text_el is not None else ""
                is_redir = redirect_el is not None
                elem.clear()

                if ns_val != "0" or is_redir or ":" in title_val:
                    continue
                art = clean_simplewiki_wikitext(title_val, raw_val)
                if art is None:
                    continue
                yield art
                emitted_bytes += len(art.encode("utf-8"))
                if max_text_bytes is not None and emitted_bytes >= max_text_bytes:
                    break
    except (EOFError, ET.ParseError):
        # Expected when `--max-mb` used an HTTP Range slice of the .xml.bz2 stream!
        return


def ensure_instruct_raw_files(
    tier: str,
    *,
    cache_root: Path | None = None,
    max_mb: float | None = None,
) -> dict[str, Path]:
    """Download/locate raw files for `oasst2` or `simplewiki` inside `~/.cache/sel/`."""
    key = canonical_instruct_tier(tier)
    root = (
        Path(cache_root).expanduser()
        if cache_root is not None
        else Path(os.environ.get("SEL_DATA_DIR", str(Path.home() / ".cache" / "sel"))).expanduser()
    )
    print_license_banner(key)
    if key in ("standard_ebooks", "standard_ebooks_all"):
        from .standard_ebooks import ensure_standard_ebooks_drama_jsonl

        se_path = ensure_standard_ebooks_drama_jsonl(cache_root=root)
        return {"standard_ebooks": se_path}

    oasst_p = _download_file(OASST2_URL, root / OASST2_FILENAME)
    if key == "oasst2":
        return {"oasst2": oasst_p}

    dolly_p = _download_file(
        DOLLY_URL,
        root / DOLLY_FILENAME,
        expected_sha256=DOLLY_SHA256,
        fallback_url=DOLLY_MAIN_URL,
    )
    full_wiki = root / SIMPLEWIKI_FILENAME
    if full_wiki.exists() and full_wiki.stat().st_size > 50_000_000:
        wiki_p = full_wiki
    elif max_mb is not None and float(max_mb) > 0 and float(max_mb) < 350.0:
        # Compressed .xml.bz2 packs ~3x raw XML (and ~1.6x cleaned prose), so a Range slice starts fast
        comp_mb = max(20, int(round(float(max_mb) * 0.75)))
        slice_p = root / f"simplewiki_slice_{comp_mb}mb.xml.bz2"
        wiki_p = _download_file(
            SIMPLEWIKI_URL,
            slice_p,
            max_download_bytes=comp_mb * 1_000_000,
        )
    else:
        wiki_p = _download_file(SIMPLEWIKI_URL, full_wiki)

    return {"oasst2": oasst_p, "dolly": dolly_p, "simplewiki": wiki_p}

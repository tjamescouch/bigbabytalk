"""CC0-verified Standard Ebooks (`z3998:drama`) play fetcher and dialogue parser.

License & Provenance Guarantees:
  - Every Standard Ebooks drama repository consists of US Public Domain source
    plays whose editorial transcription, typography, and XHTML markup are
    explicitly dedicated to the worldwide public domain under **CC0 1.0 Universal**
    (`https://creativecommons.org/publicdomain/zero/1.0/`).
  - Unlike DraCor's English corpora (`engdracor` CC BY-NC 3.0; `shakedracor`
    CC BY-NC 4.0), Standard Ebooks carries **zero NonCommercial or ShareAlike**
    restrictions.
  - Every downloaded archive is programmatically audited via
    `verify_se_cc0_license()` against `src/epub/content.opf` and
    `src/epub/text/uncopyright.xhtml` before any dialogue is extracted; any
    archive lacking explicit CC0 + US public-domain declarations is rejected.
  - Downloads run directly from `codeload.github.com/standardebooks/<slug>`
    (Standard Ebooks' recommended bulk source channel) into `~/.cache/sel/`
    using only the Python standard library — zero third-party texts are
    committed to git.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import io
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

from .corpus import normalize_text

CHAT_END_TAG = "<|end|>"
_USER_AGENT = "bigbabytalk/0.1 (Selection Calculus CC0 Standard Ebooks drama loader)"

SE_DRAMA_SUBJECT_URL = "https://standardebooks.org/subjects/drama"
SE_GITHUB_ZIP_TEMPLATE = "https://codeload.github.com/standardebooks/{slug}/zip/refs/heads/master"
SE_CACHE_JSONL = "standard_ebooks_drama_v1.jsonl"
SE_PROVENANCE_JSON = "standard_ebooks_drama_v1.provenance.json"

# Snapshot of verified Standard Ebooks Drama repositories (`github.com/standardebooks/<slug>`),
# used alongside live `/subjects/drama` discovery so offline/rate-limited runs remain deterministic.
CURATED_SE_DRAMA_SLUGS: tuple[str, ...] = (
    "aeschylus_agamemnon_gilbert-murray",
    "aeschylus_the-eumenides_gilbert-murray",
    "aeschylus_the-libation-bearers_gilbert-murray",
    "anton-chekhov_ivanov_constance-garnett",
    "anton-chekhov_the-cherry-orchard_constance-garnett",
    "anton-chekhov_the-seagull_constance-garnett",
    "anton-chekhov_three-sisters_julius-west",
    "anton-chekhov_uncle-vanya_constance-garnett",
    "aristophanes_the-birds_the-athenian-society",
    "arthur-w-pinero_the-second-mrs-tanqueray",
    "ben-jonson_the-alchemist",
    "christopher-marlowe_edward-ii",
    "christopher-marlowe_the-jew-of-malta",
    "christopher-marlowe_the-tragical-history-of-doctor-faustus",
    "eugene-oneill_the-hairy-ape",
    "george-bernard-shaw_arms-and-the-man",
    "george-bernard-shaw_back-to-methuselah",
    "george-bernard-shaw_candida",
    "george-bernard-shaw_fannys-first-play",
    "george-bernard-shaw_getting-married",
    "george-bernard-shaw_heartbreak-house",
    "george-bernard-shaw_major-barbara",
    "george-bernard-shaw_man-and-superman",
    "george-bernard-shaw_misalliance",
    "george-bernard-shaw_mrs-warrens-profession",
    "george-bernard-shaw_pygmalion",
    "george-bernard-shaw_saint-joan",
    "george-bernard-shaw_short-plays",
    "george-bernard-shaw_the-apple-cart",
    "george-bernard-shaw_the-doctors-dilemma",
    "george-bernard-shaw_the-man-of-destiny",
    "george-bernard-shaw_you-never-can-tell",
    "george-macdonald_if-i-had-a-father",
    "george-macdonald_within-and-without",
    "henrik-ibsen_a-dolls-house_r-farquharson-sharp",
    "henrik-ibsen_ghosts_william-archer",
    "henrik-ibsen_hedda-gabler_edmund-gosse_william-archer",
    "henry-van-dyke-jr_the-house-of-rimmon",
    "j-m-synge_short-plays",
    "j-m-synge_the-playboy-of-the-western-world",
    "j-m-synge_the-well-of-the-saints",
    "james-joyce_exiles",
    "john-gay_the-beggars-opera",
    "john-webster_the-duchess-of-malfi",
    "karel-capek_r-u-r_paul-selver_nigel-playfair",
    "lady-gregory_w-b-yeats_the-unicorn-from-the-stars",
    "langston-hughes_zora-neale-hurston_the-mule-bone",
    "leo-tolstoy_the-power-of-darkness_louise-maude_aylmer-maude",
    "leonid-andreyev_he-who-gets-slapped_gregory-zilboorg",
    "luigi-pirandello_six-characters-in-search-of-an-author_edward-storer",
    "mary-p-hamlin_george-arliss_hamilton",
    "moliere_tartuffe_curtis-hidden-page",
    "nikolai-gogol_the-inspector-general_thomas-seltzer",
    "noel-coward_hay-fever",
    "noel-coward_the-vortex",
    "oliver-goldsmith_she-stoops-to-conquer",
    "oscar-wilde_a-woman-of-no-importance",
    "oscar-wilde_an-ideal-husband",
    "oscar-wilde_lady-windermeres-fan",
    "oscar-wilde_the-importance-of-being-earnest",
    "philip-james-bailey_festus",
    "richard-brinsley-sheridan_the-school-for-scandal",
    "richard-steele_the-conscious-lovers",
    "ring-lardner_george-s-kaufman_june-moon",
    "roswitha-of-gandersheim_plays_christopher-st-john",
    "samuel-taylor-coleridge_robert-southey_the-fall-of-robespierre",
    "sophocles_ajax_francis-storr",
    "sophocles_antigone_francis-storr",
    "sophocles_electra_francis-storr",
    "sophocles_oedipus-at-colonus_francis-storr",
    "sophocles_oedipus-rex_francis-storr",
    "sophocles_philoctetes_francis-storr",
    "sophocles_the-trachiniae_francis-storr",
    "tom-taylor_our-american-cousin",
    "william-congreve_the-way-of-the-world",
    "william-shakespeare_a-midsummer-nights-dream",
    "william-shakespeare_alls-well-that-ends-well",
    "william-shakespeare_antony-and-cleopatra",
    "william-shakespeare_as-you-like-it",
    "william-shakespeare_coriolanus",
    "william-shakespeare_cymbeline",
    "william-shakespeare_edward-iii",
    "william-shakespeare_hamlet",
    "william-shakespeare_henry-iv-part-i",
    "william-shakespeare_henry-iv-part-ii",
    "william-shakespeare_henry-v",
    "william-shakespeare_henry-vi-part-i",
    "william-shakespeare_henry-vi-part-ii",
    "william-shakespeare_henry-vi-part-iii",
    "william-shakespeare_henry-viii",
    "william-shakespeare_john-fletcher_the-two-noble-kinsmen",
    "william-shakespeare_julius-caesar",
    "william-shakespeare_king-john",
    "william-shakespeare_king-lear",
    "william-shakespeare_loves-labours-lost",
    "william-shakespeare_macbeth",
    "william-shakespeare_measure-for-measure",
    "william-shakespeare_much-ado-about-nothing",
    "william-shakespeare_othello",
    "william-shakespeare_pericles",
    "william-shakespeare_richard-ii",
    "william-shakespeare_richard-iii",
    "william-shakespeare_romeo-and-juliet",
    "william-shakespeare_the-comedy-of-errors",
    "william-shakespeare_the-merchant-of-venice",
    "william-shakespeare_the-merry-wives-of-windsor",
    "william-shakespeare_the-taming-of-the-shrew",
    "william-shakespeare_the-tempest",
    "william-shakespeare_the-two-gentlemen-of-verona",
    "william-shakespeare_the-winters-tale",
    "william-shakespeare_timon-of-athens",
    "william-shakespeare_titus-andronicus",
    "william-shakespeare_troilus-and-cressida",
    "william-shakespeare_twelfth-night",
    "william-wycherley_the-country-wife",
    "zeami-motokiyo_plays_various-translators",
)

_SKIP_FRONT_BACK_STEMS: frozenset[str] = frozenset(
    {
        "titlepage",
        "halftitlepage",
        "imprint",
        "colophon",
        "uncopyright",
        "dramatis-personae",
        "endnotes",
        "loi",
        "dedication",
        "epigraph",
        "preface",
        "introduction",
        "foreword",
    }
)

_BLOCK_TAGS: frozenset[str] = frozenset({"p", "div", "br", "li", "blockquote", "tr"})
_SKIP_EPUB_TYPES: tuple[str, ...] = ("z3998:stage-direction", "noteref", "backlink")


@dataclass(frozen=True)
class PlayTurn:
    speaker: str
    text: str
    is_verse: bool = False


@dataclass(frozen=True)
class PlayScene:
    scene_id: str
    turns: tuple[PlayTurn, ...]


@dataclass(frozen=True)
class PlayRecord:
    slug: str
    title: str
    creators: tuple[str, ...]
    repo_url: str
    cc0_verified: bool
    scenes: tuple[PlayScene, ...]


class LicenseVerificationError(ValueError):
    """Raised when an archive lacks explicit CC0 1.0 + US public-domain declarations."""


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _epub_types_of(elem: ET.Element) -> str:
    for k, v in elem.attrib.items():
        if k.endswith("type"):
            return v or ""
    return ""


def _sanitize_play_utterance(raw: str) -> str:
    txt = raw or ""
    # Strip Standard Ebooks invisible typography joiners (U+2060 word joiner, U+200B ZWSP,
    # U+FEFF BOM, U+00AD soft hyphen) and pad em-dashes before ASCII folding so "really\u2060—just"
    # becomes clean "really - just" instead of leaking 3-byte invisible U+2060 into BPE merges.
    for zw in ("\u2060", "\u200b", "\ufeff", "\u00ad"):
        if zw in txt:
            txt = txt.replace(zw, "")
    txt = re.sub(r"(?<=\w)—(?=\w)", " - ", txt)
    txt = re.sub(r"(?<=\w)—", " -", txt)
    txt = normalize_text(txt)
    txt = txt.replace(CHAT_END_TAG, " ")
    # Remove empty brackets/parens left behind if an inline stage direction was wrapped in [] or ()
    txt = re.sub(r"\[\s*[,;:.]*\s*\]", " ", txt)
    txt = re.sub(r"\(\s*[,;:.]*\s*\)", " ", txt)
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines()]
    joined = " ".join(ln for ln in lines if ln)
    joined = joined.replace("User:", "User -").replace("Baby:", "Baby -")
    return re.sub(r"\s+", " ", joined).strip()


def _sanitize_speaker_name(raw: str) -> str:
    txt = normalize_text(raw or "")
    txt = re.sub(r"[:.]+\s*$", "", txt.strip())
    return re.sub(r"\s+", " ", txt).strip()


def verify_se_cc0_license(opf_xml: str, uncopyright_xhtml: str) -> tuple[str, tuple[str, ...]]:
    """Verify that a Standard Ebooks archive declares US Public Domain source status
    and dedicates all transcriptions/markup under CC0 1.0 Universal.

    Returns `(title, creators)` on success or raises `LicenseVerificationError`.
    """
    combined = f"{opf_xml}\n{uncopyright_xhtml}".lower()
    has_cc0 = (
        "creativecommons.org/publicdomain/zero/1.0" in combined
        or "cc0 1.0 universal" in combined
    )
    has_us_pd = (
        "free of copyright restrictions in the united states" in combined
        or "united states public domain" in combined
    )
    # Explicitly reject any NonCommercial or ShareAlike clauses
    has_nc_or_sa = (
        "creativecommons.org/licenses/by-nc" in combined
        or "creativecommons.org/licenses/by-sa" in combined
        or "noncommercial" in combined
    )
    if not has_cc0 or not has_us_pd or has_nc_or_sa:
        raise LicenseVerificationError(
            f"Archive failed CC0/US-PD verification (cc0={has_cc0}, us_pd={has_us_pd}, nc_or_sa={has_nc_or_sa})"
        )

    root = ET.fromstring(opf_xml)
    title_el = root.find(".//{*}metadata/{*}title")
    title = (title_el.text or "").strip() if title_el is not None else "Untitled"
    creators = tuple(
        (c.text or "").strip()
        for c in root.findall(".//{*}metadata/{*}creator")
        if (c.text or "").strip()
    )
    return title, creators


def _extract_speech_from_td(td_elem: ET.Element, *, inherited_verse: bool = False) -> tuple[str, bool]:
    """Extract spoken dialogue from a speech `<td>`, stripping `z3998:stage-direction`
    and footnote `noteref` subtrees while preserving XML `.tail` text and detecting `z3998:verse`.
    """
    saw_verse = inherited_verse

    def _walk(node: ET.Element, pieces: list[str], is_root: bool = False) -> None:
        nonlocal saw_verse
        etypes = _epub_types_of(node)
        if not is_root and any(skip_t in etypes for skip_t in _SKIP_EPUB_TYPES):
            return
        if "z3998:verse" in etypes:
            saw_verse = True
        ltag = _local_tag(node.tag)
        if ltag in _BLOCK_TAGS:
            pieces.append(" ")
        if node.text:
            pieces.append(node.text)
        for child in node:
            _walk(child, pieces, False)
            if child.tail:
                pieces.append(child.tail)
        if ltag in _BLOCK_TAGS:
            pieces.append(" ")

    buf: list[str] = []
    _walk(td_elem, buf, True)
    return _sanitize_play_utterance("".join(buf)), saw_verse


def _extract_persona_from_td(td_elem: ET.Element) -> str:
    """Extract speaker name from the first `<td>` of a drama table row."""
    etypes = _epub_types_of(td_elem)
    has_persona = "z3998:persona" in etypes or any(
        "z3998:persona" in _epub_types_of(desc) for desc in td_elem.iter()
    )
    if not has_persona:
        return ""
    parts: list[str] = []
    for node in td_elem.iter():
        if node is not td_elem and any(skip_t in _epub_types_of(node) for skip_t in _SKIP_EPUB_TYPES):
            continue
        if node.text:
            parts.append(node.text)
        if node is not td_elem and node.tail:
            parts.append(node.tail)
    return _sanitize_speaker_name("".join(parts))


def parse_se_drama_xhtml(xhtml_text: str, *, default_scene_id: str = "scene") -> list[PlayScene]:
    """Parse a Standard Ebooks `z3998:drama` XHTML document into ordered `PlayScene`s."""
    # Strip named HTML entities outside XML's 5 builtins if any appear; SE uses numeric/UTF-8 XHTML
    clean_xml = xhtml_text.replace("&nbsp;", " ")
    root = ET.fromstring(clean_xml)
    body = root.find(".//{*}body")
    if body is None:
        return []

    scenes: list[PlayScene] = []

    # Collect leaf dramatic sections (sections containing `<table>` rows directly, not just sub-sections)
    candidate_sections: list[tuple[str, ET.Element, bool]] = []
    for sec in body.iter():
        if _local_tag(sec.tag) != "section":
            continue
        has_child_section_with_table = any(
            _local_tag(ch.tag) == "section" and ch.find(".//{*}table") is not None for ch in sec
        )
        if has_child_section_with_table:
            continue
        if sec.find(".//{*}table") is not None:
            sid = sec.attrib.get("id") or f"{default_scene_id}_{len(candidate_sections) + 1}"
            sec_verse = "z3998:verse" in _epub_types_of(sec)
            candidate_sections.append((sid, sec, sec_verse))

    if not candidate_sections and body.find(".//{*}table") is not None:
        candidate_sections.append((default_scene_id, body, "z3998:verse" in _epub_types_of(body)))

    for sid, container, container_verse in candidate_sections:
        turns: list[PlayTurn] = []
        for tbl in container.findall(".//{*}table"):
            tbl_verse = container_verse or ("z3998:verse" in _epub_types_of(tbl))
            for tr in tbl.findall(".//{*}tr"):
                tds = [ch for ch in tr if _local_tag(ch.tag) == "td"]
                if len(tds) < 2:
                    continue
                speaker = _extract_persona_from_td(tds[0])
                if not speaker:
                    continue
                tr_verse = tbl_verse or ("z3998:verse" in _epub_types_of(tr))
                speech, is_verse = _extract_speech_from_td(tds[1], inherited_verse=tr_verse)
                if not speech:
                    continue
                turns.append(PlayTurn(speaker=speaker, text=speech, is_verse=is_verse))
        if len(turns) >= 2:
            scenes.append(PlayScene(scene_id=sid, turns=tuple(turns)))

    return scenes


def parse_se_archive_bytes(slug: str, zip_bytes: bytes) -> PlayRecord:
    """Verify CC0 license and extract spine-ordered `PlayScene`s from a Standard Ebooks repo zipball."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = zf.namelist()
        opf_entry = next((n for n in names if n.endswith("/src/epub/content.opf") or n == "src/epub/content.opf"), None)
        uncopy_entry = next(
            (n for n in names if n.endswith("/src/epub/text/uncopyright.xhtml") or n == "src/epub/text/uncopyright.xhtml"),
            None,
        )
        if opf_entry is None or uncopy_entry is None:
            raise LicenseVerificationError(f"{slug}: missing content.opf or uncopyright.xhtml")

        opf_xml = zf.read(opf_entry).decode("utf-8", errors="replace")
        uncopy_xhtml = zf.read(uncopy_entry).decode("utf-8", errors="replace")
        title, creators = verify_se_cc0_license(opf_xml, uncopy_xhtml)

        opf_dir = opf_entry.rsplit("/", 1)[0] if "/" in opf_entry else ""
        opf_root = ET.fromstring(opf_xml)
        id_to_href: dict[str, str] = {}
        for item in opf_root.findall(".//{*}manifest/{*}item"):
            iid = item.attrib.get("id")
            href = item.attrib.get("href")
            if iid and href:
                id_to_href[iid] = href

        ordered_xhtmls: list[str] = []
        for itemref in opf_root.findall(".//{*}spine/{*}itemref"):
            idref = itemref.attrib.get("idref", "")
            href = id_to_href.get(idref, "")
            if not href.endswith(".xhtml"):
                continue
            stem = Path(href).stem.lower()
            if stem in _SKIP_FRONT_BACK_STEMS:
                continue
            full_entry = f"{opf_dir}/{href}" if opf_dir else href
            if full_entry in names:
                ordered_xhtmls.append(full_entry)

        all_scenes: list[PlayScene] = []
        for entry in ordered_xhtmls:
            stem = Path(entry).stem
            xhtml_txt = zf.read(entry).decode("utf-8", errors="replace")
            if "z3998:persona" not in xhtml_txt:
                continue
            for sc in parse_se_drama_xhtml(xhtml_txt, default_scene_id=stem):
                all_scenes.append(PlayScene(scene_id=f"{stem}:{sc.scene_id}", turns=sc.turns))

    return PlayRecord(
        slug=slug,
        title=title,
        creators=creators,
        repo_url=f"https://github.com/standardebooks/{slug}",
        cc0_verified=True,
        scenes=tuple(all_scenes),
    )


def discover_se_drama_slugs(*, timeout_s: float = 15.0) -> list[str]:
    """Discover all Standard Ebooks Drama repository slugs via `/subjects/drama`,
    unioning with `CURATED_SE_DRAMA_SLUGS` so offline/transient network hiccups never drop plays.
    """
    discovered: list[str] = []
    seen: set[str] = set()
    try:
        for page in range(1, 15):
            url = f"{SE_DRAMA_SUBJECT_URL}?per-page=48&page={page}"
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                html = resp.read().decode("utf-8", errors="replace")
            found = re.findall(r'about="/ebooks/([^"]+)"', html)
            if not found:
                found = re.findall(r'href="/ebooks/([a-z0-9-]+/[a-z0-9-]+(?:/[a-z0-9-]+)?)"', html)
            added = 0
            for path in found:
                if any(seg in ("downloads", "text", "single-page") for seg in path.split("/")):
                    continue
                slug = path.strip("/").replace("/", "_")
                if slug and slug not in seen:
                    seen.add(slug)
                    discovered.append(slug)
                    added += 1
            if added == 0:
                break
    except Exception:
        pass

    for s in CURATED_SE_DRAMA_SLUGS:
        if s not in seen:
            seen.add(s)
            discovered.append(s)
    return sorted(discovered)


def _fetch_single_play_record(slug: str, timeout_s: float = 45.0) -> PlayRecord:
    url = SE_GITHUB_ZIP_TEMPLATE.format(slug=slug)
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read()
            return parse_se_archive_bytes(slug, raw)
        except LicenseVerificationError:
            raise
        except Exception as exc:
            last_err = exc
            time.sleep(0.6 * (attempt + 1))
    assert last_err is not None
    raise last_err


def ensure_standard_ebooks_drama_jsonl(
    *,
    cache_root: Path | None = None,
    max_plays: int | None = None,
    workers: int = 8,
) -> Path:
    """Download, CC0-verify, and cache all Standard Ebooks Drama plays to
    `~/.cache/sel/standard_ebooks_drama_v1.jsonl` (and `.provenance.json`).
    """
    root = (
        Path(cache_root).expanduser()
        if cache_root is not None
        else Path(os.environ.get("SEL_DATA_DIR", str(Path.home() / ".cache" / "sel"))).expanduser()
    )
    root.mkdir(parents=True, exist_ok=True)
    suffix = f"_top{int(max_plays)}" if (max_plays is not None and max_plays > 0) else ""
    jsonl_path = root / (SE_CACHE_JSONL.replace(".jsonl", f"{suffix}.jsonl"))
    prov_path = root / (SE_PROVENANCE_JSON.replace(".provenance.json", f"{suffix}.provenance.json"))

    if jsonl_path.exists() and jsonl_path.stat().st_size > 1024 and prov_path.exists():
        return jsonl_path

    slugs = discover_se_drama_slugs()
    if max_plays is not None and max_plays > 0:
        slugs = slugs[: int(max_plays)]

    print(
        f"[corpus] fetching & CC0-verifying {len(slugs)} Standard Ebooks Drama repositories "
        f"from github.com/standardebooks -> {jsonl_path}",
        flush=True,
    )
    t0 = time.time()
    records_by_slug: dict[str, PlayRecord] = {}
    skipped: list[dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        fut_map = {pool.submit(_fetch_single_play_record, s): s for s in slugs}
        done_count = 0
        for fut in as_completed(fut_map):
            s = fut_map[fut]
            done_count += 1
            try:
                rec = fut.result()
                if rec.scenes:
                    records_by_slug[s] = rec
                else:
                    skipped.append({"slug": s, "reason": "no_z3998_drama_tables"})
            except Exception as exc:
                skipped.append({"slug": s, "reason": str(exc)})
            if done_count % 20 == 0 or done_count == len(slugs):
                elapsed = max(1e-3, time.time() - t0)
                print(
                    f"         verified {done_count:>3}/{len(slugs)} repos "
                    f"({len(records_by_slug)} plays kept, {elapsed:.1f}s)",
                    flush=True,
                )

    ordered_records = [records_by_slug[s] for s in sorted(records_by_slug)]
    if not ordered_records:
        raise RuntimeError("No CC0-verified Standard Ebooks drama plays could be loaded")

    tmp_jsonl = jsonl_path.with_suffix(".jsonl.part")
    total_scenes = 0
    total_turns = 0
    with open(tmp_jsonl, "w", encoding="utf-8") as fh:
        for rec in ordered_records:
            total_scenes += len(rec.scenes)
            total_turns += sum(len(sc.turns) for sc in rec.scenes)
            payload = {
                "slug": rec.slug,
                "title": rec.title,
                "creators": list(rec.creators),
                "repo_url": rec.repo_url,
                "cc0_verified": rec.cc0_verified,
                "scenes": [
                    {
                        "scene_id": sc.scene_id,
                        "turns": [asdict(t) for t in sc.turns],
                    }
                    for sc in rec.scenes
                ],
            }
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    os.replace(tmp_jsonl, jsonl_path)

    provenance = {
        "source": "Standard Ebooks Drama Collection",
        "license": "CC0-1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "source_copyright_status": "United States Public Domain",
        "share_alike": False,
        "non_commercial": False,
        "human_authored": True,
        "llm_distilled": False,
        "verified_play_count": len(ordered_records),
        "total_scenes": total_scenes,
        "total_turns": total_turns,
        "plays": [
            {
                "slug": r.slug,
                "title": r.title,
                "creators": list(r.creators),
                "repo_url": r.repo_url,
                "cc0_verified": r.cc0_verified,
                "scenes": len(r.scenes),
                "turns": sum(len(sc.turns) for sc in r.scenes),
            }
            for r in ordered_records
        ],
        "skipped": skipped,
    }
    prov_path.write_text(json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return jsonl_path


def load_cached_se_plays(jsonl_path: Path) -> list[PlayRecord]:
    """Load `PlayRecord`s from a cached `standard_ebooks_drama_v1.jsonl` file."""
    records: list[PlayRecord] = []
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not obj.get("cc0_verified"):
                raise LicenseVerificationError(f"Cached play {obj.get('slug')} is not marked cc0_verified")
            scenes = tuple(
                PlayScene(
                    scene_id=str(sc["scene_id"]),
                    turns=tuple(
                        PlayTurn(
                            speaker=_sanitize_speaker_name(str(t["speaker"])),
                            text=_sanitize_play_utterance(str(t["text"])),
                            is_verse=bool(t.get("is_verse", False)),
                        )
                        for t in sc.get("turns", [])
                    ),
                )
                for sc in obj.get("scenes", [])
            )
            records.append(
                PlayRecord(
                    slug=str(obj["slug"]),
                    title=str(obj["title"]),
                    creators=tuple(str(c) for c in obj.get("creators", [])),
                    repo_url=str(obj["repo_url"]),
                    cc0_verified=True,
                    scenes=scenes,
                )
            )
    return records


def _format_user_baby_window(utterances: list[str]) -> str:
    """Format an even-length list of alternating utterances into `User:` / `Baby:` + `<|end|>`."""
    assert len(utterances) >= 2 and len(utterances) % 2 == 0
    lines: list[str] = []
    for idx, utt in enumerate(utterances):
        role = "User" if (idx % 2 == 0) else "Baby"
        lines.append(f"{role}: {utt}")
    lines.append(CHAT_END_TAG)
    return "\n".join(lines)


def _slice_alternating_run(
    run_utts: list[str],
    *,
    max_turns: int = 8,
    max_chars: int = 1350,
    stride_turns: int = 6,
) -> list[str]:
    """Slice an alternating 2-speaker utterance sequence into self-contained even-turn
    `User:` / `Baby:` blocks bounded to fit small-model `L=192..256` context windows.
    """
    blocks: list[str] = []
    n = len(run_utts)
    if n < 2:
        return blocks

    i = 0
    while i + 1 < n:
        win: list[str] = []
        chars = 0
        j = i
        while j + 1 < n and len(win) + 2 <= max_turns:
            u_txt = run_utts[j]
            b_txt = run_utts[j + 1]
            pair_chars = len(u_txt) + len(b_txt) + 16
            if win and (chars + pair_chars > max_chars):
                break
            if not win and pair_chars > max_chars * 2:
                # Skip extreme multi-page monologues that exceed 2x context window
                break
            win.extend([u_txt, b_txt])
            chars += pair_chars
            j += 2

        if len(win) >= 2:
            blocks.append(_format_user_baby_window(win))
            step = max(2, min(len(win), stride_turns - (stride_turns % 2)))
            i += step
        else:
            i += 2
    return blocks


def extract_play_dialogue_blocks(
    play: PlayRecord,
    *,
    prose_only: bool = True,
    augment_perspective: bool = False,
    max_turns: int = 8,
    max_chars: int = 1350,
) -> tuple[list[str], list[str]]:
    """Convert one `PlayRecord` into `(pretrain_blocks, multi_turn_sft_blocks)`.

    - `prose_only=True`: drops `z3998:verse` poetic speeches and breaks runs at
      dropped verse turns so unrelated lines are never stitched together.
    - Merges consecutive turns by the same speaker within a contiguous segment.
    - Extracts maximal 2-speaker (`A <-> B`) alternating exchanges for multi-turn
      `User:` / `Baby:` SFT, plus adjacent cross-speaker responses in 3+-person
      room scenes for Phase 1 pretraining.
    - When `augment_perspective=True` (used strictly on `train` plays, never on
      `val` or `test`), also includes the 1-turn-shifted `(B=User, A=Baby)` dyadic
      orientation for runs of length >= 3.
    """
    pretrain_blocks: list[str] = []
    sft_blocks: list[str] = []
    seen_pre: set[str] = set()
    seen_sft: set[str] = set()

    def _add_pre(b: str) -> None:
        if b not in seen_pre:
            seen_pre.add(b)
            pretrain_blocks.append(b)

    def _add_sft(b: str) -> None:
        if b not in seen_sft:
            seen_sft.add(b)
            sft_blocks.append(b)
        _add_pre(b)

    for sc in play.scenes:
        # Split scene into contiguous segments (breaking at skipped verse turns if prose_only)
        segments: list[list[PlayTurn]] = []
        cur_seg: list[PlayTurn] = []
        for t in sc.turns:
            if prose_only and t.is_verse:
                if len(cur_seg) >= 2:
                    segments.append(cur_seg)
                cur_seg = []
                continue
            if len(t.text) < 2:
                continue
            if cur_seg and cur_seg[-1].speaker == t.speaker:
                merged_txt = f"{cur_seg[-1].text} {t.text}".strip()
                cur_seg[-1] = PlayTurn(speaker=t.speaker, text=merged_txt, is_verse=t.is_verse)
            else:
                cur_seg.append(t)
        if len(cur_seg) >= 2:
            segments.append(cur_seg)

        for seg in segments:
            n = len(seg)
            # 1. Extract maximal contiguous 2-speaker (A <-> B) dyadic runs
            idx = 0
            while idx + 1 < n:
                sp_a = seg[idx].speaker
                sp_b = seg[idx + 1].speaker
                end = idx + 2
                while end < n and seg[end].speaker in (sp_a, sp_b):
                    end += 1
                dyad_utts = [t.text for t in seg[idx:end]]
                primary_wins = _slice_alternating_run(
                    dyad_utts,
                    max_turns=max_turns,
                    max_chars=max_chars,
                )
                for blk in primary_wins:
                    if len(dyad_utts) >= 4:
                        _add_sft(blk)
                    else:
                        _add_pre(blk)

                if augment_perspective and len(dyad_utts) >= 3:
                    shifted_wins = _slice_alternating_run(
                        dyad_utts[1:],
                        max_turns=max_turns,
                        max_chars=max_chars,
                    )
                    for blk in shifted_wins:
                        if len(dyad_utts) >= 5:
                            _add_sft(blk)
                        else:
                            _add_pre(blk)

                # Advance to the last turn of this dyad so any handoff (B <-> C) is also captured
                idx = max(idx + 1, end - 1)

    # Fallback if a very short play only had 2-turn exchanges: ensure sft_blocks is non-empty
    if not sft_blocks and pretrain_blocks:
        sft_blocks = list(pretrain_blocks)

    return pretrain_blocks, sft_blocks

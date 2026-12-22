"""Unit and planted-bug tests for CC0-verified Standard Ebooks (`z3998:drama`) play
ingestion, license enforcement, stage-direction & verse filtering, and whole-play
disjoint `prepare_chat_workspace` sharding.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import pytest

from bigbabytalk.chat import normalize_corpus_tier, prepare_chat_workspace
from bigbabytalk.instruct_corpora import INSTRUCT_LICENSE_SPECS, canonical_instruct_tier
from bigbabytalk.standard_ebooks import (
    CHAT_END_TAG,
    LicenseVerificationError,
    PlayRecord,
    PlayScene,
    PlayTurn,
    extract_play_dialogue_blocks,
    parse_se_archive_bytes,
    parse_se_drama_xhtml,
    verify_se_cc0_license,
)

VALID_OPF = """<?xml version="1.0" encoding="utf-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:title>The Importance of Being Earnest</dc:title>
    <dc:creator>Oscar Wilde</dc:creator>
    <dc:subject>Drama</dc:subject>
    <dc:rights>The source text and artwork in this ebook are believed to be in the United States public domain; that is, they are believed to be free of copyright restrictions in the United States.</dc:rights>
  </metadata>
  <manifest>
    <item id="titlepage.xhtml" href="text/titlepage.xhtml" media-type="application/xhtml+xml"/>
    <item id="act-1.xhtml" href="text/act-1.xhtml" media-type="application/xhtml+xml"/>
    <item id="uncopyright.xhtml" href="text/uncopyright.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="titlepage.xhtml"/>
    <itemref idref="act-1.xhtml"/>
    <itemref idref="uncopyright.xhtml"/>
  </spine>
</package>
"""

VALID_UNCOPYRIGHT = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml">
  <body>
    <p>May you do good and not evil. Dedicated to the worldwide public domain via the
    <a href="https://creativecommons.org/publicdomain/zero/1.0/">CC0 1.0 Universal Public Domain Dedication</a>.</p>
  </body>
</html>
"""

SAMPLE_ACT_XHTML = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops">
  <body epub:type="bodymatter z3998:drama z3998:fiction">
    <section id="act-1" epub:type="chapter z3998:scene">
      <table>
        <tbody>
          <tr>
            <td/>
            <td><i epub:type="z3998:stage-direction">Enter <b epub:type="z3998:persona">Algernon</b> and <b epub:type="z3998:persona">Lane</b>.</i></td>
          </tr>
          <tr>
            <td epub:type="z3998:persona">Algernon</td>
            <td>Did you hear what I was playing, <abbr>Mr.</abbr> Lane?<a href="endnotes.xhtml#note-1" epub:type="noteref">1</a></td>
          </tr>
          <tr>
            <td epub:type="z3998:persona">Lane</td>
            <td><i epub:type="z3998:stage-direction">Arranging tea on the table.</i> I didn't think it polite to listen, sir.</td>
          </tr>
          <tr>
            <td epub:type="z3998:persona">Algernon</td>
            <td>I'm sorry for that, for your sake. <i epub:type="z3998:stage-direction">Pauses.</i> I don't play accurately&#8288;—&#8288;anyone can play accurately&#8288;—&#8288;but I play with wonderful expression.</td>
          </tr>
          <tr>
            <td epub:type="z3998:persona">Lane</td>
            <td>Yes, sir.</td>
          </tr>
          <tr>
            <td epub:type="z3998:persona">Chorus</td>
            <td epub:type="z3998:verse"><p><span>Hark! The blank verse stanza rings afar,</span><br/><span>And must not leak when prose_only is true.</span></p></td>
          </tr>
        </tbody>
      </table>
    </section>
  </body>
</html>
"""


def _make_se_zip(
    *,
    opf: str = VALID_OPF,
    uncopyright: str = VALID_UNCOPYRIGHT,
    act1: str = SAMPLE_ACT_XHTML,
    slug: str = "oscar-wilde_earnest",
) -> bytes:
    buf = io.BytesIO()
    prefix = f"{slug}-master/src/epub"
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{prefix}/content.opf", opf)
        zf.writestr(f"{prefix}/text/titlepage.xhtml", "<html xmlns='http://www.w3.org/1999/xhtml'><body/></html>")
        zf.writestr(f"{prefix}/text/act-1.xhtml", act1)
        zf.writestr(f"{prefix}/text/uncopyright.xhtml", uncopyright)
    return buf.getvalue()


def test_license_gate_accepts_cc0_and_rejects_nc_or_missing_cc0() -> None:
    title, creators = verify_se_cc0_license(VALID_OPF, VALID_UNCOPYRIGHT)
    assert title == "The Importance of Being Earnest"
    assert creators == ("Oscar Wilde",)

    # Planted bug 1: CC BY-NC 3.0 / NonCommercial clause (like engdracor) MUST be rejected
    nc_uncopy = VALID_UNCOPYRIGHT.replace(
        "https://creativecommons.org/publicdomain/zero/1.0/",
        "https://creativecommons.org/licenses/by-nc/3.0/",
    ).replace("CC0 1.0 Universal", "Attribution-NonCommercial 3.0")
    with pytest.raises(LicenseVerificationError):
        verify_se_cc0_license(VALID_OPF, nc_uncopy)

    # Planted bug 2: ShareAlike clause MUST be rejected for the CC0 gate
    sa_uncopy = VALID_UNCOPYRIGHT + "\n<!-- creativecommons.org/licenses/by-sa/4.0 -->"
    with pytest.raises(LicenseVerificationError):
        verify_se_cc0_license(VALID_OPF, sa_uncopy)

    # Planted bug 3: Missing US Public Domain status MUST be rejected
    non_pd_opf = VALID_OPF.replace(
        "free of copyright restrictions in the United States",
        "under active copyright until 2055",
    ).replace("United States public domain", "all rights reserved")
    with pytest.raises(LicenseVerificationError):
        verify_se_cc0_license(non_pd_opf, VALID_UNCOPYRIGHT)


def test_xhtml_parser_strips_stage_directions_and_noterefs_preserving_tail_text() -> None:
    scenes = parse_se_drama_xhtml(SAMPLE_ACT_XHTML, default_scene_id="act-1")
    assert len(scenes) == 1
    turns = scenes[0].turns
    assert len(turns) == 5

    # Standalone stage direction row ("Enter Algernon and Lane") was skipped
    assert turns[0].speaker == "Algernon"
    # <abbr>Mr.</abbr> preserved; <a epub:type="noteref">1</a> stripped!
    assert turns[0].text == "Did you hear what I was playing, Mr. Lane?"
    assert not turns[0].is_verse

    # Inline leading stage direction ("Arranging tea on the table.") stripped, tail preserved!
    assert turns[1].speaker == "Lane"
    assert turns[1].text == "I didn't think it polite to listen, sir."

    # Mid-sentence stage direction ("Pauses.") and U+2060 word-joiner em-dashes cleaned without leaking U+2060!
    assert turns[2].speaker == "Algernon"
    assert "Pauses" not in turns[2].text
    assert "\u2060" not in turns[2].text
    assert "accurately - anyone can play accurately - but" in turns[2].text
    assert "I'm sorry for that, for your sake." in turns[2].text
    assert "wonderful expression." in turns[2].text

    # Verse row is explicitly flagged is_verse=True
    assert turns[4].speaker == "Chorus"
    assert turns[4].is_verse is True


def test_archive_extraction_and_prose_vs_verse_dialogue_formatting() -> None:
    raw_zip = _make_se_zip()
    rec = parse_se_archive_bytes("oscar-wilde_earnest", raw_zip)
    assert rec.cc0_verified is True
    assert rec.title == "The Importance of Being Earnest"

    # Prose-only mode drops the Chorus z3998:verse turn
    pre_prose, sft_prose = extract_play_dialogue_blocks(rec, prose_only=True, augment_perspective=True)
    assert len(sft_prose) >= 1
    joined_prose = "\n\n".join(pre_prose)
    assert "Hark! The blank verse" not in joined_prose
    assert "User: Did you hear what I was playing, Mr. Lane?" in joined_prose
    assert "Baby: I didn't think it polite to listen, sir." in joined_prose
    assert joined_prose.strip().endswith(CHAT_END_TAG)

    # All-drama mode retains z3998:verse turns
    pre_all, _ = extract_play_dialogue_blocks(rec, prose_only=False, augment_perspective=False)
    assert any("Hark! The blank verse" in blk for blk in pre_all)


def test_whole_play_disjoint_workspace_sharding_and_tier_aliases(tmp_path: Path, monkeypatch) -> None:
    assert normalize_corpus_tier("plays") == "standard_ebooks"
    assert normalize_corpus_tier("drama") == "standard_ebooks"
    assert normalize_corpus_tier("plays_all") == "standard_ebooks_all"
    assert canonical_instruct_tier("plays") == "standard_ebooks"
    assert INSTRUCT_LICENSE_SPECS["standard_ebooks"]["license"] == "CC0-1.0"
    assert INSTRUCT_LICENSE_SPECS["standard_ebooks"]["share_alike"] is False

    # Synthesize 8 distinct CC0 plays with unique vocabulary markers per play to prove
    # zero play/scene leakage across train, val, and test splits!
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    jsonl_p = cache_dir / "standard_ebooks_drama_v1.jsonl"
    prov_p = cache_dir / "standard_ebooks_drama_v1.provenance.json"

    records = []
    for idx in range(8):
        marker = f"PLAYMARKER{idx}UNIQUE"
        turns = [
            PlayTurn(speaker="Alice", text=f"Hello from {marker}, have you read the morning letter?"),
            PlayTurn(speaker="Bob", text=f"Indeed I read {marker} twice before breakfast today."),
            PlayTurn(speaker="Alice", text=f"And what did you think of the proposal in {marker}?"),
            PlayTurn(speaker="Bob", text=f"I thought {marker} was remarkably sensible and direct."),
        ]
        rec = PlayRecord(
            slug=f"author_{idx}_play_{idx}",
            title=f"Play {idx}",
            creators=(f"Author {idx}",),
            repo_url=f"https://github.com/standardebooks/author_{idx}_play_{idx}",
            cc0_verified=True,
            scenes=(PlayScene(scene_id="act-1", turns=tuple(turns)),),
        )
        records.append(rec)

    with open(jsonl_p, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(
                json.dumps(
                    {
                        "slug": r.slug,
                        "title": r.title,
                        "creators": list(r.creators),
                        "repo_url": r.repo_url,
                        "cc0_verified": True,
                        "scenes": [
                            {
                                "scene_id": s.scene_id,
                                "turns": [
                                    {"speaker": t.speaker, "text": t.text, "is_verse": t.is_verse}
                                    for t in s.turns
                                ],
                            }
                            for s in r.scenes
                        ],
                    }
                )
                + "\n"
            )
    prov_p.write_text(json.dumps({"license": "CC0-1.0", "verified_play_count": 8}), encoding="utf-8")
    monkeypatch.setenv("SEL_DATA_DIR", str(cache_dir))

    ws = prepare_chat_workspace(
        work_dir=tmp_path / "work",
        vocab_size=320,
        corpus_tier="plays",
        seed=7,
    )
    assert ws.has_chat_sft is True
    assert ws.train_tokens > 0
    assert ws.chat_train_tokens > 0
    assert ws.val_tokens > 0
    assert ws.test_tokens > 0

    tr_decoded = ws.bpe.decode(ws.open_stream(ws.train_bin, ws.train_tokens))
    va_decoded = ws.bpe.decode(ws.open_stream(ws.val_bin, ws.val_tokens))
    te_decoded = ws.bpe.decode(ws.open_stream(ws.test_bin, ws.test_tokens))

    tr_markers = {f"PLAYMARKER{i}UNIQUE" for i in range(8) if f"PLAYMARKER{i}UNIQUE" in tr_decoded}
    va_markers = {f"PLAYMARKER{i}UNIQUE" for i in range(8) if f"PLAYMARKER{i}UNIQUE" in va_decoded}
    te_markers = {f"PLAYMARKER{i}UNIQUE" for i in range(8) if f"PLAYMARKER{i}UNIQUE" in te_decoded}

    assert len(tr_markers) == 6
    assert len(va_markers) == 1
    assert len(te_markers) == 1
    # Strictly disjoint whole-play partitions: zero overlap across train/val/test!
    assert tr_markers.isdisjoint(va_markers)
    assert tr_markers.isdisjoint(te_markers)
    assert va_markers.isdisjoint(te_markers)

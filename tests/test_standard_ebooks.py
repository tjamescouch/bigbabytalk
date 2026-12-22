"""Unit and planted-bug tests for CC0-verified Standard Ebooks (`z3998:drama`) play
ingestion, license enforcement, stage-direction & verse filtering, and whole-play
disjoint `prepare_chat_workspace` sharding.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

THIS_DIR = Path(__file__).resolve().parent
PKG_ROOT = THIS_DIR.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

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


class StandardEbooksDramaTests(unittest.TestCase):
    def test_license_gate_accepts_cc0_and_rejects_nc_or_missing_cc0(self) -> None:
        title, creators = verify_se_cc0_license(VALID_OPF, VALID_UNCOPYRIGHT)
        self.assertEqual(title, "The Importance of Being Earnest")
        self.assertEqual(creators, ("Oscar Wilde",))

        # Planted bug 1: CC BY-NC 3.0 / NonCommercial clause (like engdracor) MUST be rejected
        nc_uncopy = VALID_UNCOPYRIGHT.replace(
            "https://creativecommons.org/publicdomain/zero/1.0/",
            "https://creativecommons.org/licenses/by-nc/3.0/",
        ).replace("CC0 1.0 Universal", "Attribution-NonCommercial 3.0")
        with self.assertRaises(LicenseVerificationError):
            verify_se_cc0_license(VALID_OPF, nc_uncopy)

        # Planted bug 2: ShareAlike clause MUST be rejected for the CC0 gate
        sa_uncopy = VALID_UNCOPYRIGHT + "\n<!-- creativecommons.org/licenses/by-sa/4.0 -->"
        with self.assertRaises(LicenseVerificationError):
            verify_se_cc0_license(VALID_OPF, sa_uncopy)

        # Planted bug 3: Missing US Public Domain status MUST be rejected
        non_pd_opf = VALID_OPF.replace(
            "free of copyright restrictions in the United States",
            "under active copyright until 2055",
        ).replace("United States public domain", "all rights reserved")
        with self.assertRaises(LicenseVerificationError):
            verify_se_cc0_license(non_pd_opf, VALID_UNCOPYRIGHT)

    def test_xhtml_parser_strips_stage_directions_and_noterefs_preserving_tail_text(self) -> None:
        scenes = parse_se_drama_xhtml(SAMPLE_ACT_XHTML, default_scene_id="act-1")
        self.assertEqual(len(scenes), 1)
        turns = scenes[0].turns
        self.assertEqual(len(turns), 5)

        # Standalone stage direction row ("Enter Algernon and Lane") was skipped
        self.assertEqual(turns[0].speaker, "Algernon")
        # <abbr>Mr.</abbr> preserved; <a epub:type="noteref">1</a> stripped!
        self.assertEqual(turns[0].text, "Did you hear what I was playing, Mr. Lane?")
        self.assertFalse(turns[0].is_verse)

        # Inline leading stage direction ("Arranging tea on the table.") stripped, tail preserved!
        self.assertEqual(turns[1].speaker, "Lane")
        self.assertEqual(turns[1].text, "I didn't think it polite to listen, sir.")

        # Mid-sentence stage direction ("Pauses.") and U+2060 word-joiner em-dashes cleaned!
        self.assertEqual(turns[2].speaker, "Algernon")
        self.assertNotIn("Pauses", turns[2].text)
        self.assertNotIn("\u2060", turns[2].text)
        self.assertIn("accurately - anyone can play accurately - but", turns[2].text)
        self.assertIn("I'm sorry for that, for your sake.", turns[2].text)
        self.assertIn("wonderful expression.", turns[2].text)

        # Verse row is explicitly flagged is_verse=True
        self.assertEqual(turns[4].speaker, "Chorus")
        self.assertTrue(turns[4].is_verse)

    def test_archive_extraction_and_prose_vs_verse_dialogue_formatting(self) -> None:
        raw_zip = _make_se_zip()
        rec = parse_se_archive_bytes("oscar-wilde_earnest", raw_zip)
        self.assertTrue(rec.cc0_verified)
        self.assertEqual(rec.title, "The Importance of Being Earnest")

        # Prose-only mode drops the Chorus z3998:verse turn
        pre_prose, sft_prose = extract_play_dialogue_blocks(rec, prose_only=True, augment_perspective=True)
        self.assertGreaterEqual(len(sft_prose), 1)
        joined_prose = "\n\n".join(pre_prose)
        self.assertNotIn("Hark! The blank verse", joined_prose)
        self.assertIn("User: Did you hear what I was playing, Mr. Lane?", joined_prose)
        self.assertIn("Baby: I didn't think it polite to listen, sir.", joined_prose)
        self.assertTrue(joined_prose.strip().endswith(CHAT_END_TAG))

        # All-drama mode retains z3998:verse turns
        pre_all, _ = extract_play_dialogue_blocks(rec, prose_only=False, augment_perspective=False)
        self.assertTrue(any("Hark! The blank verse" in blk for blk in pre_all))

    def test_whole_play_disjoint_workspace_sharding_and_tier_aliases(self) -> None:
        self.assertEqual(normalize_corpus_tier("plays"), "standard_ebooks")
        self.assertEqual(normalize_corpus_tier("drama"), "standard_ebooks")
        self.assertEqual(normalize_corpus_tier("plays_all"), "standard_ebooks_all")
        self.assertEqual(canonical_instruct_tier("plays"), "standard_ebooks")
        self.assertEqual(INSTRUCT_LICENSE_SPECS["standard_ebooks"]["license"], "CC0-1.0")
        self.assertFalse(INSTRUCT_LICENSE_SPECS["standard_ebooks"]["share_alike"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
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

            prev_env = os.environ.get("SEL_DATA_DIR")
            os.environ["SEL_DATA_DIR"] = str(cache_dir)
            try:
                ws = prepare_chat_workspace(
                    work_dir=tmp_path / "work",
                    vocab_size=320,
                    corpus_tier="plays",
                    seed=7,
                )
            finally:
                if prev_env is None:
                    os.environ.pop("SEL_DATA_DIR", None)
                else:
                    os.environ["SEL_DATA_DIR"] = prev_env

            self.assertTrue(ws.has_chat_sft)
            self.assertGreater(ws.train_tokens, 0)
            self.assertGreater(ws.chat_train_tokens, 0)
            self.assertGreater(ws.val_tokens, 0)
            self.assertGreater(ws.test_tokens, 0)

            tr_decoded = ws.bpe.decode(ws.open_stream(ws.train_bin, ws.train_tokens))
            va_decoded = ws.bpe.decode(ws.open_stream(ws.val_bin, ws.val_tokens))
            te_decoded = ws.bpe.decode(ws.open_stream(ws.test_bin, ws.test_tokens))

            tr_markers = {f"PLAYMARKER{i}UNIQUE" for i in range(8) if f"PLAYMARKER{i}UNIQUE" in tr_decoded}
            va_markers = {f"PLAYMARKER{i}UNIQUE" for i in range(8) if f"PLAYMARKER{i}UNIQUE" in va_decoded}
            te_markers = {f"PLAYMARKER{i}UNIQUE" for i in range(8) if f"PLAYMARKER{i}UNIQUE" in te_decoded}

            self.assertEqual(len(tr_markers), 6)
            self.assertEqual(len(va_markers), 1)
            self.assertEqual(len(te_markers), 1)
            self.assertTrue(tr_markers.isdisjoint(va_markers))
            self.assertTrue(tr_markers.isdisjoint(te_markers))
            self.assertTrue(va_markers.isdisjoint(te_markers))


if __name__ == "__main__":
    unittest.main()

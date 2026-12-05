"""The prerequisite maps must match every chapter's `prereqs`.

The maps are images (docs/assets/partN/prerequisites.png for each Part and
docs/assets/book/part-dependencies.png for the whole book), so
tests/tools/data/prerequisite_maps.yaml records the edges they draw. These
tests check that record against the front matter, that the Part-level arrows
follow from it, and that every index page still shows its map.
"""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "docs" / "book"
ASSETS = ROOT / "docs" / "assets"
MAPS = yaml.safe_load((Path(__file__).parent / "data" / "prerequisite_maps.yaml").read_text())
_FM_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)
PART_DIRS = sorted(p for p in BOOK.glob("part*") if p.is_dir())


def _chapters(folder=BOOK):
    out = {}
    for f in folder.rglob("ch*.md"):
        meta = yaml.safe_load(_FM_RE.match(f.read_text(encoding="utf-8")).group(1))
        out[f.stem] = (f.parent.name, meta)
    return out


def _num(slug):
    return int(slug[2:4])


def _front_matter_edges():
    return {(_num(pre), _num(slug)) for slug, (_, meta) in _chapters().items()
            for pre in meta.get("prereqs") or []}


def test_recorded_edges_match_front_matter():
    recorded = {tuple(e) for e in MAPS["chapter_edges"]}
    assert recorded == _front_matter_edges(), (
        "a chapter's prereqs changed: redraw its Part map and update prerequisite_maps.yaml")


def test_part_edges_follow_from_chapter_edges():
    part_of = {_num(slug): part for slug, (part, _) in _chapters().items()}
    derived = {(part_of[a], part_of[b]) for a, b in _front_matter_edges()
               if a in part_of and part_of[a] != part_of[b]}
    assert {tuple(e) for e in MAPS["part_edges"]} == derived


def test_prereqs_point_backward():
    for slug, (_, meta) in _chapters().items():
        for pre in meta.get("prereqs") or []:
            assert _num(pre) < _num(slug), f"{slug} lists later chapter {pre}"


def test_book_index_shows_the_part_map():
    text = (BOOK / "index.md").read_text(encoding="utf-8")
    assert "assets/book/part-dependencies.png" in text
    assert (ASSETS / "book" / "part-dependencies.png").is_file()
    assert "```mermaid" not in text


@pytest.mark.parametrize("part", PART_DIRS, ids=lambda p: p.name)
def test_part_index_shows_its_map(part):
    text = (part / "index.md").read_text(encoding="utf-8")
    assert f"assets/{part.name}/prerequisites.png" in text
    assert (ASSETS / part.name / "prerequisites.png").is_file()
    assert "```mermaid" not in text

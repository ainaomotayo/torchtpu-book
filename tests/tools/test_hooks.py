import re
from pathlib import Path

import pytest
import yaml

from tools.hooks import insert_opener, prose_word_count, reading_minutes, render_opener

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "docs" / "book"
_FM_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)


def test_opener_reading_time_and_prereqs():
    out = render_opener({"prereqs": ["ch03-torchtpu-stack"]},
                        {"ch03-torchtpu-stack": "The TorchTPU stack"}, words=6600)
    assert "35 min" in out
    assert "The TorchTPU stack" in out and "ch03-torchtpu-stack.md" in out


def test_opener_shows_only_reading_time():
    out = render_opener({"tags": ["understand"], "prereqs": []}, {}, words=100)
    assert out == (
        '<div class="chapter-opener" markdown="0">\n'
        '<span class="chapter-minutes">5 min read</span>\n'
        "</div>\n\n"
    )


def test_opener_without_prereqs():
    out = render_opener({"prereqs": []}, {}, words=100)
    assert "Prerequisites" not in out
    assert "5 min" in out


def test_opener_ignores_hand_written_minutes():
    out = render_opener({"minutes": 35}, {}, words=9001)
    assert "50 min" in out and "35 min" not in out


def test_opener_honours_minutes_override():
    out = render_opener({"minutes_override": 12}, {}, words=9001)
    assert "12 min" in out and "50 min" not in out


@pytest.mark.parametrize("words,minutes", [
    (0, 5), (1, 5), (1000, 5), (1001, 10), (2000, 10), (2001, 15), (7000, 35), (11400, 60),
])
def test_reading_minutes_rounds_up_to_five(words, minutes):
    assert reading_minutes(words) == minutes


def test_word_count_counts_prose_words():
    assert prose_word_count("One two three.\n\nFour, five-six seven.\n") == 6


def test_word_count_skips_front_matter():
    md = "---\ntitle: \"Many words in a title here\"\nminutes: 35\n---\n\nTwo words.\n"
    assert prose_word_count(md) == 2


def test_word_count_skips_fenced_code_including_indented_and_mermaid():
    md = (
        "Alpha beta.\n\n"
        "```python\nx = torch.ones(3)  # lots of code words here\n```\n\n"
        "!!! note \"Note\"\n    Gamma delta.\n\n    ```bash\n    pip install a b c d\n    ```\n\n"
        "~~~\nmore code words\n~~~\n\n"
        "```mermaid\nflowchart LR\n    a --> b\n```\n"
    )
    # "Alpha beta." + admonition marker words (note, Note) + "Gamma delta."
    assert prose_word_count(md) == 6


def test_word_count_skips_image_alt_text_and_html_tags():
    md = (
        "![A very long alt text describing the picture in detail](../assets/x.png)\n\n"
        '*Caption with four words.*\n\n'
        '<span class="note">Note</span> it.\n'
    )
    assert prose_word_count(md) == 6


def test_word_count_keeps_link_text_not_url():
    assert prose_word_count("See [chapter two here](ch02-rooflines.md) now.") == 5


def _chapter_minutes():
    out = {}
    for f in BOOK.rglob("ch*.md"):
        text = f.read_text(encoding="utf-8")
        meta = yaml.safe_load(_FM_RE.match(text).group(1))
        out[f.name] = meta.get("minutes_override") or reading_minutes(prose_word_count(text))
    return out


def test_chapters_have_no_hand_written_minutes():
    for f in BOOK.rglob("ch*.md"):
        meta = yaml.safe_load(_FM_RE.match(f.read_text(encoding="utf-8")).group(1))
        assert "minutes" not in meta, f"{f.name} still sets minutes; use minutes_override"


@pytest.mark.parametrize("part", sorted(p for p in BOOK.glob("part*") if p.is_dir()),
                         ids=lambda p: p.name)
def test_part_table_minutes_match_reading_time(part):
    minutes = _chapter_minutes()
    text = (part / "index.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| \[[^\]]*\]\((ch\d\d-[a-z0-9-]+\.md)\) \|.*\| (\d+) \|$", text, re.M)
    chapters = sorted(f.name for f in part.glob("ch*.md"))
    assert sorted(r[0] for r in rows) == chapters
    for name, shown in rows:
        assert int(shown) == minutes[name], f"{part.name} table shows {shown} min for {name}"


def test_insert_opener_goes_after_first_h1():
    md = "---\nchapter: 1\n---\n# Title\n\nBody\n"
    out = insert_opener(md, "OPENER\n")
    assert out.index("# Title") < out.index("OPENER") < out.index("Body")


def test_insert_opener_skips_h1_in_code_fence():
    md = "```\n# not a title\n```\n# Real\nBody\n"
    out = insert_opener(md, "OPENER\n")
    assert out.index("# Real") < out.index("OPENER")


def test_insert_opener_without_h1_prepends():
    assert insert_opener("Body\n", "OPENER\n").startswith("OPENER")

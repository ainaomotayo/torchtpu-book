"""MkDocs hook: insert a chapter opener below the H1 (reading time and prerequisites).

Loaded by path from mkdocs.yml, so it uses no package-relative imports.

Reading time is computed from the page's prose word count (see
`prose_word_count`) at `WORDS_PER_MINUTE`, rounded up to the next
`ROUND_TO_MINUTES`. Front matter `minutes_override: N` replaces it.
"""
import math
import os
import re

import yaml

_SLUG_RE = re.compile(r"^ch\d\d-[a-z0-9-]+$")
_FM_RE = re.compile(r"\A---\n(.*?)\n---\n", re.S)
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_COMMENT_RE = re.compile(r"<!--.*?-->", re.S)
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_TAG_RE = re.compile(r"<[^>\n]+>")
_WORD_RE = re.compile(r"\S*[A-Za-z0-9]\S*")

WORDS_PER_MINUTE = 200  # technical prose
ROUND_TO_MINUTES = 5


def _strip_fenced_code(text):
    out, fence = [], None
    for line in text.split("\n"):
        m = _FENCE_RE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
                continue
            out.append(line)
        elif m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) \
                and not line.strip()[len(m.group(1)):].strip():
            fence = None
    return "\n".join(out)


def prose_word_count(markdown):
    """Count prose words, leaving out front matter, fenced code (including
    Mermaid), image alt text, link targets, HTML tags and comments."""
    text = _FM_RE.sub("", markdown, count=1)
    text = _strip_fenced_code(text)
    text = _COMMENT_RE.sub(" ", text)
    text = _IMAGE_RE.sub(" ", text)
    text = _LINK_RE.sub(r"\1", text)
    text = _TAG_RE.sub(" ", text)
    return len(_WORD_RE.findall(text))


def reading_minutes(words, wpm=WORDS_PER_MINUTE, step=ROUND_TO_MINUTES):
    """Minutes to read `words`, rounded up to the next multiple of `step` (at least `step`)."""
    return max(step, math.ceil(words / (wpm * step)) * step)


def chapter_minutes(meta, words):
    """The opener's minutes: `minutes_override` if set, else computed from `words`."""
    override = (meta or {}).get("minutes_override")
    return int(override) if override else reading_minutes(words)


def render_opener(meta, slug_titles, links=None, words=0):
    """Return the opener block for a chapter.

    words is the page's prose word count, used for the reading time unless
    meta sets `minutes_override`. links optionally maps a prereq slug to the
    href to use; the default is the bare filename `<slug>.md`.
    """
    links = links or {}
    out = (
        '<div class="chapter-opener" markdown="0">\n'
        f'<span class="chapter-minutes">{chapter_minutes(meta, words)} min read</span>\n'
        "</div>\n"
    )
    prereqs = meta.get("prereqs") or []
    if prereqs:
        items = ", ".join(
            f"[{slug_titles.get(s, s)}]({links.get(s, s + '.md')})" for s in prereqs
        )
        out += f"\n**Prerequisites:** {items}\n"
    return out + "\n"


def _chapter_index(files):
    """Map chapter slug to (src_uri, title) using each page's front matter."""
    index = {}
    for f in files:
        if not f.src_uri.endswith(".md"):
            continue
        slug = os.path.basename(f.src_uri)[:-3]
        if not _SLUG_RE.match(slug):
            continue
        title = slug
        try:
            with open(f.abs_src_path, encoding="utf-8") as fh:
                m = _FM_RE.match(fh.read())
            if m:
                title = (yaml.safe_load(m.group(1)) or {}).get("title", slug)
        except OSError:
            pass
        index[slug] = (f.src_uri, title)
    return index


def insert_opener(markdown, opener):
    """Put `opener` right after the first H1 line (outside code fences); prepend if there is none."""
    lines = markdown.split("\n")
    fence = None
    for i, line in enumerate(lines):
        m = _FENCE_RE.match(line)
        if fence is None:
            if m:
                fence = m.group(1)
            elif line.startswith("# "):
                return "\n".join(lines[:i + 1]) + "\n\n" + opener + "\n".join(lines[i + 1:]).lstrip("\n")
        elif m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence):
            fence = None
    return opener + markdown


def on_page_markdown(markdown, page, config, files, **kwargs):
    meta = page.meta or {}
    if "chapter" not in meta:
        return markdown
    index = _chapter_index(files)
    here = os.path.dirname(page.file.src_uri) or "."
    titles = {s: t for s, (_, t) in index.items()}
    links = {s: os.path.relpath(u, here).replace(os.sep, "/") for s, (u, _) in index.items()}
    return insert_opener(markdown, render_opener(meta, titles, links, prose_word_count(markdown)))

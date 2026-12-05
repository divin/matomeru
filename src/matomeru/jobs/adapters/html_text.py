"""Shared HTML-to-text conversion for platform adapters."""

from __future__ import annotations

from html.parser import HTMLParser


class TextExtractor(HTMLParser):
    """Collect text from HTML, resolving entities, dropping script/style.

    Block-level element boundaries become newlines so a posting
    description keeps its paragraph structure for the reranker/LLM.
    """

    _BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "br", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip_depth += 1
        elif tag in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in self._BLOCK_TAGS:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def text(self) -> str:
        """Join chunks, collapse runs of whitespace per line, trim."""
        raw = "".join(self._chunks)
        lines = [" ".join(line.split()) for line in raw.split("\n")]
        return "\n".join(line for line in lines if line)


def html_to_text(html: str) -> str:
    """Strip HTML to plain text: no tags, entities resolved, no scripts."""
    extractor = TextExtractor()
    extractor.feed(html)
    return extractor.text().strip()


def unescape_html(text: str) -> str:
    """Resolve HTML entities in a plain string via a text extractor pass."""
    if "&" not in text:
        return text
    extractor = TextExtractor()
    extractor.feed(f"<p>{text}</p>")
    return extractor.text()

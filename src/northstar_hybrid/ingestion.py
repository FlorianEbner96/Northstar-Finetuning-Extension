"""Load approved Markdown sources and split them into citable chunks.

Policy paragraphs are already coherent evidence units, so each paragraph is one
chunk; a condition is never separated from its consequence. `## ` headings open
a new section. A sliding window is only a fallback for paragraphs longer than
`max_words`, which no current source triggers.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from .models import Chunk


@dataclass(frozen=True)
class Document:
    """One approved source document."""

    document_id: str
    title: str
    text: str
    source_path: str


def load_documents(source_dir: Path, root: Path) -> list[Document]:
    """Load every `*.md` file; the file stem is the citation ID."""

    documents: list[Document] = []
    for path in sorted(source_dir.glob("*.md")):
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"Expected a '# ' title on the first line of {path.name}")
        title = lines[0].removeprefix("# ").strip()
        body = "\n".join(lines[1:]).strip()
        if not title or not body:
            raise ValueError(f"Expected a non-empty title and body in {path.name}")
        documents.append(
            Document(
                document_id=path.stem,
                title=title,
                text=body,
                source_path=path.resolve().relative_to(root.resolve()).as_posix(),
            )
        )
    if not documents:
        raise ValueError(f"No Markdown documents found in {source_dir}")
    return documents


def _windows(words: list[str], max_words: int, overlap_words: int) -> list[list[str]]:
    """Split an overlong paragraph into overlapping windows."""

    if len(words) <= max_words:
        return [words]
    step = max_words - overlap_words
    windows = []
    for start in range(0, len(words), step):
        windows.append(words[start : start + max_words])
        if start + max_words >= len(words):
            break
    return windows


def _passages(text: str) -> list[tuple[str | None, str]]:
    """Return (section, paragraph) pairs; `## ` lines set the section."""

    section: str | None = None
    passages: list[tuple[str | None, str]] = []
    for block in text.split("\n\n"):
        lines: list[str] = []
        for line in block.strip().splitlines():
            if line.startswith("## "):
                if lines:
                    passages.append((section, " ".join(lines)))
                    lines = []
                section = line.removeprefix("## ").strip()
            elif line.strip():
                lines.append(line.strip())
        if lines:
            passages.append((section, " ".join(lines)))
    return passages


def chunk_documents(
    docs: list[Document], max_words: int = 120, overlap_words: int = 20
) -> list[Chunk]:
    """Create paragraph chunks with citation metadata."""

    if max_words <= 0 or not 0 <= overlap_words < max_words:
        raise ValueError("Use max_words > 0 and 0 <= overlap_words < max_words.")
    chunks: list[Chunk] = []
    for doc in docs:
        position = 0
        for section, paragraph in _passages(doc.text):
            for words in _windows(paragraph.split(), max_words, overlap_words):
                text = " ".join(words)
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.document_id}-{position}",
                        document_id=doc.document_id,
                        title=doc.title,
                        section=section,
                        position=position,
                        text=text,
                        word_count=len(words),
                        source_path=doc.source_path,
                        content_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    )
                )
                position += 1
    return chunks


def embed_text(chunk: Chunk) -> str:
    """Text given to both encoders: the title anchors short paragraphs to their topic."""

    return f"{chunk.title}\n{chunk.text}"

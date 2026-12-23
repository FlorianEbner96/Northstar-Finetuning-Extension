import re
from itertools import pairwise
from pathlib import Path

import pytest

from northstar_hybrid.ingestion import chunk_documents, embed_text, load_documents

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "data" / "knowledge_base"


def _write(tmp_path: Path, name: str, content: str) -> Path:
    source = tmp_path / "kb"
    source.mkdir(exist_ok=True)
    (source / name).write_text(content, encoding="utf-8")
    return source


def test_loads_all_six_documents():
    docs = load_documents(KB, ROOT)

    assert len(docs) == 6
    assert [d.document_id for d in docs] == sorted(p.stem for p in KB.glob("*.md"))
    assert all(d.title and not d.title.startswith("#") for d in docs)


def test_chunk_metadata():
    chunks = chunk_documents(load_documents(KB, ROOT))

    by_doc: dict[str, list[int]] = {}
    for chunk in chunks:
        assert chunk.document_id and chunk.title and chunk.text
        assert chunk.chunk_id == f"{chunk.document_id}-{chunk.position}"
        assert chunk.source_path.startswith("data/knowledge_base/")
        assert "\\" not in chunk.source_path
        assert re.fullmatch(r"[0-9a-f]{64}", chunk.content_sha256)
        assert chunk.word_count == len(chunk.text.split())
        by_doc.setdefault(chunk.document_id, []).append(chunk.position)
    assert all(positions == list(range(len(positions))) for positions in by_doc.values())


def test_paragraphs_are_kept_intact():
    chunks = chunk_documents(load_documents(KB, ROOT))

    assert all("\n" not in chunk.text for chunk in chunks)
    assert len([c for c in chunks if c.document_id == "refunds"]) == 3
    assert len(chunks) == 16


def test_heading_starts_new_chunk_and_sets_section(tmp_path):
    source = _write(tmp_path, "doc.md", "# Title\n\n## A\nfirst para\n\n## B\nsecond para\n")

    chunks = chunk_documents(load_documents(source, tmp_path))

    assert [(c.section, c.text) for c in chunks] == [("A", "first para"), ("B", "second para")]


def test_long_paragraph_windows_with_overlap(tmp_path):
    words = [f"w{i}" for i in range(300)]
    source = _write(tmp_path, "long.md", "# Long\n\n" + " ".join(words) + "\n")

    chunks = chunk_documents(load_documents(source, tmp_path))

    windows = [c.text.split() for c in chunks]
    assert all(len(window) <= 120 for window in windows)
    assert len(windows) > 1
    for left, right in pairwise(windows):
        assert left[-20:] == right[:20]
    assert windows[-1][-1] == "w299"


def test_missing_title_raises(tmp_path):
    source = _write(tmp_path, "bad.md", "no heading here\n")

    with pytest.raises(ValueError):
        load_documents(source, tmp_path)


def test_invalid_window_args():
    docs = load_documents(KB, ROOT)

    with pytest.raises(ValueError):
        chunk_documents(docs, max_words=20, overlap_words=20)


def test_embed_text_is_title_plus_text():
    chunk = chunk_documents(load_documents(KB, ROOT))[0]

    assert embed_text(chunk) == f"{chunk.title}\n{chunk.text}"

"""Dense and sparse (BM25) encoders.

BM25 is split between this module and Qdrant: documents store the saturated,
length-normalized term frequency, queries store 1.0 per term, and the sparse
vector's `Modifier.IDF` makes Qdrant multiply in the inverse document frequency
at query time. The dot product is then the classic BM25 score.
"""

import hashlib
import re
from collections import Counter
from typing import Protocol

import numpy as np

SparseVec = tuple[list[int], list[float]]

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]*")

# Function words only. Negations ("not", "never", "no", "does", "without") are
# deliberately kept: several policies hinge on them.
STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for", "from",
        "how", "i", "if", "in", "is", "it", "its", "my", "of", "on", "or", "our",
        "should", "so", "that", "the", "their", "this", "to", "was", "we", "what",
        "when", "where", "which", "who", "will", "with", "you", "your",
    }
)  # fmt: skip

# Words ending in "s" that are not plurals.
_NOT_PLURAL = frozenset({"does", "has", "was", "always", "across", "less", "status"})


def tokenize(text: str) -> list[str]:
    """Lowercase terms without stopwords, with light plural stripping."""

    tokens = []
    for token in _TOKEN_RE.findall(text.lower()):
        if token in STOPWORDS:
            continue
        if (
            len(token) > 3
            and token.endswith("s")
            and not token.endswith(("ss", "us", "is"))
            and token not in _NOT_PLURAL
        ):
            token = token[:-1]
        tokens.append(token)
    return tokens


def term_index(term: str) -> int:
    """Stable 32-bit index for a term (Qdrant sparse indices are uint32)."""

    return int.from_bytes(hashlib.sha256(term.encode("utf-8")).digest()[:4], "big")


class DenseEncoder(Protocol):
    """Contract for dense encoders: unit-length float32 rows."""

    name: str
    dimension: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Real semantic embeddings from a pinned sentence-transformers model on CPU."""

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, kept lazy

        self.name = model_name if revision is None else f"{model_name}@{revision}"
        self._model = SentenceTransformer(model_name, revision=revision, device="cpu")
        self.dimension = int(self.encode(["dimension probe"]).shape[1])

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


class HashDenseEncoder:
    """Hashed bag-of-words vectors. For offline tests only, not for reported metrics."""

    name = "hash-bow (test only)"

    def __init__(self, dimension: int = 512) -> None:
        self.dimension = dimension

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                matrix[row, term_index(token) % self.dimension] += 1.0
            norm = float(np.linalg.norm(matrix[row]))
            if norm:
                matrix[row] /= norm
        return matrix


class BM25SparseEncoder:
    """BM25 term-frequency side; IDF is applied by Qdrant."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.avg_len: float | None = None

    def fit(self, texts: list[str]) -> None:
        """Learn the average document length of the corpus."""

        lengths = [len(tokenize(text)) for text in texts]
        self.avg_len = max(sum(lengths) / len(lengths), 1.0) if lengths else 1.0

    def encode_documents(self, texts: list[str]) -> list[SparseVec]:
        if self.avg_len is None:
            raise RuntimeError("Call fit() on the corpus before encoding documents.")
        vectors = []
        for text in texts:
            tokens = tokenize(text)
            norm = self.k1 * (1 - self.b + self.b * len(tokens) / self.avg_len)
            counts = Counter(term_index(token) for token in tokens)
            indices = sorted(counts)
            values = [counts[i] * (self.k1 + 1) / (counts[i] + norm) for i in indices]
            vectors.append((indices, values))
        return vectors

    def encode_query(self, text: str) -> SparseVec:
        indices = sorted({term_index(token) for token in tokenize(text)})
        return indices, [1.0] * len(indices)

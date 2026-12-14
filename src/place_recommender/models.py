"""Build numeric retrieval artifacts and score local queries."""

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy import sparse
from sklearn import __version__ as sklearn_version
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from threadpoolctl import threadpool_limits

from .io import atomic_path

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
VERSION = 1
MODES = ("legacy", "word", "char", "lexical", "semantic", "hybrid")


@dataclass(frozen=True)
class Ranking:
    """Parameters shared by training, offline evaluation and serving."""

    seed: int = 0
    word_weight: float = 0.80
    lexical_min: float = 0.10
    semantic_min: float = 0.24
    hybrid_lexical_weight: float = 0.50
    rrf_k: int = 20
    rating_weight: float = 0.0
    diversity_weight: float = 0.0

    def __post_init__(self):
        unit = (self.word_weight, self.lexical_min, self.semantic_min, self.hybrid_lexical_weight)
        if (
            any(type(value) not in {float, int} or not 0 <= value <= 1 for value in unit)
            or type(self.seed) is not int
            or not 0 <= self.seed < 2**32
            or type(self.rrf_k) is not int
            or self.rrf_k <= 0
            or any(
                type(v) not in {float, int} or not 0 <= v <= 0.1
                for v in (self.rating_weight, self.diversity_weight)
            )
        ):
            raise ValueError("Ranking settings are outside their supported ranges")


VECTOR_OPTIONS = {
    "legacy": {},
    "word": {"ngram_range": (1, 2), "stop_words": "english", "strip_accents": "unicode"},
    "char": {
        "analyzer": "char_wb",
        "ngram_range": (3, 5),
        "strip_accents": "unicode",
        "min_df": 1,
        "max_features": 30_000,
    },
}


def document(row: dict) -> str:
    return " ".join([row["name"], " ".join(row["categories"]), row["description"]])


def read_catalogue(path: Path) -> tuple[list[dict], str]:
    # Read and hash the same open file, even if prepare replaces the path.
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        rows = pq.read_table(stream).to_pylist()
    return rows, digest


def make_encoder(offline: bool):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(1)

    encoder = SentenceTransformer(
        MODEL_ID,
        revision=MODEL_REVISION,
        device="cpu",
        trust_remote_code=False,
        local_files_only=offline,
        model_kwargs={"use_safetensors": True},
    )
    return encoder


def encode(encoder, texts: list[str]) -> np.ndarray:
    return encoder.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)


def save_index(data: dict, name: str, vectorizer: TfidfVectorizer, matrix) -> None:
    data[f"{name}_vocabulary"] = np.asarray(
        json.dumps({term: int(position) for term, position in vectorizer.vocabulary_.items()})
    )
    data[f"{name}_idf"] = vectorizer.idf_
    data[f"{name}_values"] = matrix.data
    data[f"{name}_indices"] = matrix.indices
    data[f"{name}_indptr"] = matrix.indptr


def train(
    catalogue: Path,
    artifact: Path,
    ranking: Ranking,
    *,
    semantic: bool = False,
    offline: bool = True,
) -> None:
    rows, digest = read_catalogue(catalogue)
    if len(rows) < 2 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Training needs two or more uniquely identified destinations")
    model = {
        "manifest": np.asarray(
            json.dumps(
                {
                    "version": VERSION,
                    "catalogue_sha256": digest,
                    "catalogue_size": len(rows),
                    "sklearn": sklearn_version,
                    "training_ranking": asdict(ranking),
                    "semantic_model": MODEL_ID if semantic else None,
                    "semantic_revision": MODEL_REVISION if semantic else None,
                }
            )
        ),
    }
    texts = [document(row) for row in rows]
    for name, options in VECTOR_OPTIONS.items():
        vectorizer = TfidfVectorizer(**options, dtype=np.float32)
        corpus = [row["description"] or row["name"] for row in rows] if name == "legacy" else texts
        matrix = vectorizer.fit_transform(corpus)
        if name == "legacy":
            with threadpool_limits(limits=1):
                # Squared Euclidean clustering on L2-normalized TF-IDF, as in the original.
                kmeans = KMeans(n_clusters=2, random_state=ranking.seed, n_init=10).fit(matrix)
            model["centers"] = kmeans.cluster_centers_
            model["labels"] = kmeans.labels_
        else:
            save_index(model, name, vectorizer, matrix)
        if name == "legacy":
            model["legacy_vocabulary"] = np.asarray(
                json.dumps(
                    {term: int(position) for term, position in vectorizer.vocabulary_.items()}
                )
            )
            model["legacy_idf"] = vectorizer.idf_
    if semantic:
        model["embeddings"] = encode(make_encoder(offline), texts)
    with atomic_path(artifact) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, **model)


def load_vectorizer(name: str, arrays) -> TfidfVectorizer:
    idf = arrays[f"{name}_idf"]
    vocab = json.loads(arrays[f"{name}_vocabulary"].item())
    if (
        idf.ndim != 1
        or not isinstance(vocab, dict)
        or any(type(position) is not int for position in vocab.values())
        or sorted(vocab.values()) != list(range(len(idf)))
    ):
        raise ValueError(f"Invalid {name} vocabulary")
    if not np.isfinite(idf).all() or (idf <= 0).any():
        raise ValueError(f"Invalid {name} IDF")
    vectorizer = TfidfVectorizer(**VECTOR_OPTIONS[name], dtype=np.float32, vocabulary=vocab)
    vectorizer.idf_ = idf
    return vectorizer


def row_cosine(matrix, query) -> np.ndarray:
    """Dot products of unit rows, returning a single score per destination."""
    product = (matrix @ query.T).tocoo()
    scores = np.zeros(matrix.shape[0], dtype=np.float32)
    scores[product.row] = product.data
    return scores


class Index:
    """Read-only query index with restricted, non-pickle artifact loading."""

    def __init__(self, catalogue: Path, artifact: Path, *, expected_seed: int | None = None):
        if not artifact.is_file():
            raise FileNotFoundError(f"Missing artifact {artifact}. Run place train first.")
        self.rows, digest = read_catalogue(catalogue)
        ids = [row["id"] for row in self.rows]
        if len(set(ids)) != len(ids):
            raise ValueError("Catalogue contains duplicate destination IDs")
        self.vectorizers: dict = {}
        self.matrices: dict = {}
        with np.load(artifact, allow_pickle=False) as arrays:
            self.manifest = json.loads(arrays["manifest"].item())
            if not isinstance(self.manifest, dict):
                raise ValueError("Invalid artifact manifest")
            expected = (VERSION, digest, len(self.rows), sklearn_version)
            actual = tuple(
                self.manifest[k]
                for k in ("version", "catalogue_sha256", "catalogue_size", "sklearn")
            )
            if expected != actual:
                raise ValueError(
                    "Artifact does not match the catalogue or runtime. Rebuild with place train."
                )
            training = self.manifest.get("training_ranking")
            if not isinstance(training, dict) or (
                expected_seed is not None and training.get("seed") != expected_seed
            ):
                raise ValueError(
                    "Artifact seed does not match configuration. Rebuild with place train."
                )
            for mode in VECTOR_OPTIONS:
                vectorizer = load_vectorizer(mode, arrays)
                self.vectorizers[mode] = vectorizer
                if mode != "legacy":
                    matrix = sparse.csr_matrix(
                        tuple(arrays[f"{mode}_{name}"] for name in ("values", "indices", "indptr")),
                        shape=(len(self.rows), len(vectorizer.idf_)),
                    )
                    matrix.check_format(full_check=True)
                    if not np.isfinite(matrix.data).all():
                        raise ValueError(f"Non-finite values in {mode} index")
                    self.matrices[mode] = matrix
            self.centers = arrays["centers"]
            self.labels = arrays["labels"]
            if (
                self.centers.shape != (2, len(self.vectorizers["legacy"].idf_))
                or not np.isfinite(self.centers).all()
                or self.labels.shape != (len(self.rows),)
                or not np.isin(self.labels, [0, 1]).all()
            ):
                raise ValueError("Invalid legacy cluster artifact")
            self.embeddings = arrays["embeddings"] if "embeddings" in arrays else None
            if (self.embeddings is None) != (self.manifest["semantic_model"] is None):
                raise ValueError("Semantic manifest and artifact arrays disagree")
        self.encoder = None
        if self.embeddings is not None:
            if (
                self.manifest["semantic_model"] != MODEL_ID
                or self.manifest["semantic_revision"] != MODEL_REVISION
                or self.embeddings.shape != (len(self.rows), 384)
                or not np.isfinite(self.embeddings).all()
                or not np.allclose(np.linalg.norm(self.embeddings, axis=1), 1, atol=1e-4)
            ):
                raise ValueError("Invalid semantic artifact")
            self.encoder = make_encoder(offline=True)
        self.categories = sorted({c for row in self.rows for c in row["categories"]})
        self.states = sorted({row["state"] for row in self.rows})

    @property
    def modes(self) -> tuple[str, ...]:
        return MODES if self.embeddings is not None else MODES[:4]

    def scores(self, mode: str, query: str, indices: np.ndarray) -> np.ndarray:
        if mode == "semantic":
            if self.embeddings is None:
                raise ValueError("Semantic artifact unavailable")
            return self.embeddings[indices] @ encode(self.encoder, [query])[0]
        vector = self.vectorizers[mode].transform([query])
        return row_cosine(self.matrices[mode][indices], vector)

    def cluster(self, query: str) -> int:
        q = self.vectorizers["legacy"].transform([query])
        distances = (self.centers**2).sum(axis=1) - 2 * (q @ self.centers.T)[0]
        return int(np.argmin(distances))

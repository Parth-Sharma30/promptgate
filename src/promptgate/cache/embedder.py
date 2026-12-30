"""Pluggable text embedders (pure-Python local n-gram & Ollama) and cosine similarity."""

from __future__ import annotations

import itertools
import math
import os
import re
from collections import Counter
from typing import Protocol

import httpx

Vector = dict[str, float] | list[float]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "could",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "give",
        "how",
        "i",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "please",
        "should",
        "tell",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "work",
        "works",
        "would",
        "you",
        "your",
    }
)


class Embedder(Protocol):
    """Protocol implemented by PromptGate text embedding backends."""

    def embed(self, text: str) -> Vector:
        """Convert input text into a sparse dict or dense float list embedding."""
        ...


def cosine_similarity(vec_a: Vector, vec_b: Vector) -> float:
    """Compute cosine similarity for either sparse dict[str, float] or dense list[float]."""
    if isinstance(vec_a, dict) and isinstance(vec_b, dict):
        if not vec_a or not vec_b:
            return 0.0
        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a
        dot = sum(val * vec_b.get(key, 0.0) for key, val in vec_a.items())
        norm_a = math.sqrt(sum(val * val for val in vec_a.values()))
        norm_b = math.sqrt(sum(val * val for val in vec_b.values()))
    elif isinstance(vec_a, list) and isinstance(vec_b, list):
        if len(vec_a) != len(vec_b):
            raise ValueError(f"Dense vector length mismatch: {len(vec_a)} != {len(vec_b)}.")
        if not vec_a:
            return 0.0
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
    else:
        raise TypeError("Both vectors must share the same representation (dict or list).")

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = dot / (norm_a * norm_b)
    return max(-1.0, min(1.0, score))


def _light_stem(token: str) -> str:
    """Lightweight suffix normalization so paraphrases like cache/caching share features."""
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    if len(token) > 4 and token.endswith("e"):
        return token[:-1]
    return token


class LocalNGramEmbedder:
    """Zero-dependency pure-Python stopword-filtered word + char 3-gram L2 embedder."""

    def embed(self, text: str) -> dict[str, float]:
        raw_tokens = _TOKEN_RE.findall(text.lower())
        filtered = [tok for tok in raw_tokens if tok not in _STOPWORDS]
        if not filtered:
            filtered = raw_tokens
        if not filtered:
            return {}

        stems = [_light_stem(tok) for tok in filtered]
        features: Counter[str] = Counter()

        # Word unigrams (strong semantic anchor)
        for stem in stems:
            features[f"w:{stem}"] += 1.5

        # Word bigrams (light phrase structure)
        for first, second in itertools.pairwise(stems):
            features[f"b:{first}_{second}"] += 0.6

        # Character 3-grams over stems (morphological/typo resilience)
        for stem in stems:
            padded = stem if len(stem) >= 3 else f"_{stem}_"
            for idx in range(len(padded) - 2):
                features[f"c:{padded[idx : idx + 3]}"] += 0.5

        norm = math.sqrt(sum(val * val for val in features.values()))
        if norm == 0.0:
            return {}
        return {key: round(val / norm, 6) for key, val in features.items()}


class OllamaEmbedder:
    """Dense neural embedder backed by local Ollama /api/embed via httpx."""

    def __init__(
        self,
        host: str | None = None,
        model: str = "nomic-embed-text",
        timeout: float = 30.0,
    ) -> None:
        self.host = (host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed(self, text: str) -> list[float]:
        url = f"{self.host}/api/embed"
        resp = httpx.post(
            url,
            json={"model": self.model, "input": text},
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        if not isinstance(data, dict):
            raise TypeError("Unexpected Ollama embed response: expected JSON object.")

        embeddings = data.get("embeddings")
        if (
            not isinstance(embeddings, list)
            or not embeddings
            or not isinstance(embeddings[0], list)
        ):
            raise ValueError("Unexpected Ollama embed response: missing embeddings[0].")
        return [float(x) for x in embeddings[0]]


def create_embedder(name: str = "local_tfidf") -> Embedder:
    """Factory returning an Embedder backend by config name."""
    key = name.strip().lower()
    if key in {"local_tfidf", "local", "ngram"}:
        return LocalNGramEmbedder()
    if key == "ollama":
        return OllamaEmbedder()
    raise ValueError(f"Unsupported embedder: {name!r}. Expected 'local_tfidf' or 'ollama'.")

"""Comprehensive tests for L1 exact LRU cache, embedders, L2 semantic cache, and TwoTierCache."""

from __future__ import annotations

from pathlib import Path

import pytest

from promptgate.cache import ExactLRUCache, SemanticCache, TwoTierCache, create_embedder
from promptgate.cache.embedder import LocalNGramEmbedder, cosine_similarity
from promptgate.cache.exact import build_exact_key
from promptgate.models import ChatChoice, ChatCompletionResponse, ChatMessage, UsageStats


def _sample_response(resp_id: str, text: str, model: str = "llama3.2:latest") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id=resp_id,
        created=1_700_000_000,
        model=model,
        choices=[ChatChoice(index=0, message=ChatMessage(role="assistant", content=text))],
        usage=UsageStats(prompt_tokens=10, completion_tokens=20, total_tokens=30),
    )


def test_exact_lru_hit_miss_eviction_and_ttl() -> None:
    now = [100.0]
    cache = ExactLRUCache(max_entries=2, ttl_seconds=10, clock=lambda: now[0])

    r1 = _sample_response("1", "one")
    r2 = _sample_response("2", "two")
    r3 = _sample_response("3", "three")

    assert cache.get("missing") is None
    cache.put("k1", r1)
    cache.put("k2", r2)
    assert cache.size() == 2

    # Accessing k1 refreshes its recency, so adding k3 must evict k2 (not k1)
    hit1 = cache.get("k1")
    assert hit1 is not None
    assert hit1.hit_type == "EXACT_HIT"
    assert hit1.similarity == 1.0
    assert hit1.hit_count == 1
    assert hit1.response.id == "1"

    cache.put("k3", r3)
    assert cache.get("k2") is None
    assert cache.get("k1") is not None
    assert cache.get("k3") is not None

    # Advance past TTL -> lazy expiry removes entries
    now[0] += 11.0
    assert cache.get("k1") is None
    assert cache.size() == 0


def test_local_ngram_embedder_similarity_tiers() -> None:
    embedder = create_embedder("local_tfidf")
    assert isinstance(embedder, LocalNGramEmbedder)

    v1 = embedder.embed("Explain LRU cache in Python")
    v2 = embedder.embed("How does LRU caching work in Python?")
    v3 = embedder.embed("What is the weather forecast for Tokyo tomorrow?")

    identical = cosine_similarity(v1, v1)
    paraphrase = cosine_similarity(v1, v2)
    unrelated = cosine_similarity(v1, v3)

    assert identical == pytest.approx(1.0, abs=1e-4)
    assert paraphrase >= 0.70
    assert unrelated < 0.25

    # Dense list vector cosine check
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)


def test_semantic_cache_persistence_hits_expiry_list_and_purge(tmp_path: Path) -> None:
    db_path = tmp_path / "semantic.db"
    now = [1_700_000_000.0]
    embedder = create_embedder("local_tfidf")
    resp = _sample_response("sem-1", "An LRU cache evicts the least recently used item.")

    with SemanticCache(
        db_path,
        embedder=embedder,
        threshold=0.70,
        ttl_seconds=60,
        clock=lambda: now[0],
    ) as sc1:
        key = build_exact_key(
            [ChatMessage(role="user", content="Explain LRU cache in Python")],
            model="llama3.2:latest",
            temperature=0.2,
        )
        sc1.store(key, "Explain LRU cache in Python", "llama3.2:latest", resp)

    # Re-open fresh SemanticCache instance on the same SQLite DB file
    with SemanticCache(
        db_path,
        embedder=embedder,
        threshold=0.70,
        ttl_seconds=60,
        clock=lambda: now[0],
    ) as sc2:
        hit = sc2.lookup("How does LRU caching work in Python?", "llama3.2:latest")
        assert hit is not None
        assert hit.hit_type == "SEMANTIC_HIT"
        assert hit.similarity >= 0.70
        assert hit.hit_count == 1
        assert hit.response.choices[0].message.content == resp.choices[0].message.content

        # Second lookup increments hit_count in SQLite
        hit2 = sc2.lookup("How does LRU caching work in Python?", "llama3.2:latest")
        assert hit2 is not None
        assert hit2.hit_count == 2

        entries = sc2.list_entries(limit=10)
        assert len(entries) == 1
        assert entries[0].hit_count == 2
        assert "LRU cache" in entries[0].prompt_preview

        # Advance past TTL -> expired row is ignored
        now[0] += 120.0
        assert sc2.lookup("Explain LRU cache in Python", "llama3.2:latest") is None

        deleted = sc2.purge()
        assert deleted == 1
        assert sc2.list_entries() == []


def test_two_tier_cache_promotion_and_purge(tmp_path: Path) -> None:
    db_path = tmp_path / "two_tier.db"
    embedder = create_embedder("local_tfidf")
    exact = ExactLRUCache(max_entries=10, ttl_seconds=600)

    with SemanticCache(db_path, embedder=embedder, threshold=0.70, ttl_seconds=600) as semantic:
        cache = TwoTierCache(exact, semantic)
        orig_msgs = [ChatMessage(role="user", content="Explain LRU cache in Python")]
        para_msgs = [ChatMessage(role="user", content="How does LRU caching work in Python?")]
        resp = _sample_response("tt-1", "Use OrderedDict or functools.lru_cache.")

        assert cache.lookup(orig_msgs, "llama3.2:latest", 0.2) is None
        cache.store(orig_msgs, "llama3.2:latest", 0.2, resp)

        # 1. Exact original hits L1
        h1 = cache.lookup(orig_msgs, "llama3.2:latest", 0.2)
        assert h1 is not None
        assert h1.hit_type == "EXACT_HIT"

        # 2. Paraphrase misses L1, hits L2, and gets promoted into L1
        h2 = cache.lookup(para_msgs, "llama3.2:latest", 0.2)
        assert h2 is not None
        assert h2.hit_type == "SEMANTIC_HIT"

        # 3. Repeated paraphrase now hits L1 directly
        h3 = cache.lookup(para_msgs, "llama3.2:latest", 0.2)
        assert h3 is not None
        assert h3.hit_type == "EXACT_HIT"

        # 4. Purge clears both L1 and L2
        assert cache.purge() == 1
        assert exact.size() == 0
        assert semantic.list_entries() == []
        assert cache.lookup(orig_msgs, "llama3.2:latest", 0.2) is None

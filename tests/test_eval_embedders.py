"""평가용 임베딩 제공자(`eval/embedders.py`) 테스트.

OpenAI 호출은 가짜 클라이언트로 대체한다. 여기서 확인하는 것은 "실제 임베딩
값"이 아니라 **키가 없을 때 조용히 대체하지 않고 실패하는지**, 캐시가 API 호출을
줄이는지, fake 임베더가 결정적인지다.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from eval.embedders import (
    CachedEmbedder,
    EmbedderError,
    FakeHashEmbedder,
    OpenAIEmbedder,
    build_embedder,
)


class _Embedding:
    def __init__(self, embedding: list[float]):
        self.embedding = embedding


class _Response:
    def __init__(self, data):
        self.data = data


class _EmbeddingsResource:
    def __init__(self):
        self.calls: list[tuple[str, list[str]]] = []

    def create(self, model: str, input):  # noqa: A002 - OpenAI SDK와 같은 이름
        self.calls.append((model, list(input)))
        return _Response([_Embedding([float(len(text)), 1.0]) for text in input])


class _FakeClient:
    def __init__(self):
        self.embeddings = _EmbeddingsResource()


class CountingEmbedder:
    """호출 횟수를 세는 최소 임베더 (CachedEmbedder 검증용)."""

    name = "counting"

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[float(len(text))] for text in texts]


class TestOpenAIEmbedder:
    def test_uses_injected_client(self):
        client = _FakeClient()
        embedder = OpenAIEmbedder(model="text-embedding-3-small", client=client)

        assert embedder.name == "openai:text-embedding-3-small"
        assert embedder.embed(["가", "나다"]) == [[1.0, 1.0], [2.0, 1.0]]
        assert client.embeddings.calls == [("text-embedding-3-small", ["가", "나다"])]

    def test_empty_input_skips_api_call(self):
        client = _FakeClient()
        assert OpenAIEmbedder(client=client).embed([]) == []
        assert client.embeddings.calls == []

    def test_missing_key_is_an_error(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(EmbedderError) as caught:
            OpenAIEmbedder()
        assert "OPENAI_API_KEY" in str(caught.value)

    def test_explicit_key_is_used(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        # 클라이언트를 주입하지 않았으므로 실제 OpenAI 클라이언트를 만든다(네트워크 호출 없음).
        embedder = OpenAIEmbedder(api_key="sk-test")
        assert embedder.name.startswith("openai:")


class TestFakeHashEmbedder:
    def test_is_deterministic_and_normalized(self):
        embedder = FakeHashEmbedder(dimension=8)
        first = embedder.embed(["사랑 한국 근현대사"])[0]
        second = embedder.embed(["사랑 한국 근현대사"])[0]
        assert first == second
        assert len(first) == 8
        assert sum(value * value for value in first) == pytest.approx(1.0)

    def test_different_text_gives_different_vector(self):
        embedder = FakeHashEmbedder(dimension=8)
        assert embedder.embed(["사랑"])[0] != embedder.embed(["역사"])[0]

    def test_text_without_tokens_falls_back_to_unit_vector(self):
        vector = FakeHashEmbedder(dimension=4).embed(["   "])[0]
        assert vector == [1.0, 0.0, 0.0, 0.0]

    def test_empty_input_returns_empty_list(self):
        assert FakeHashEmbedder().embed([]) == []


class TestCachedEmbedder:
    def test_second_call_uses_cache(self, tmp_path):
        inner = CountingEmbedder()
        cache = tmp_path / "cache" / "embeddings.json"
        embedder = CachedEmbedder(inner, cache)

        assert embedder.embed(["a", "bb"]) == [[1.0], [2.0]]
        assert embedder.embed(["a", "bb"]) == [[1.0], [2.0]]
        assert inner.calls == [["a", "bb"]]
        assert json.loads(cache.read_text(encoding="utf-8")) == {"a": [1.0], "bb": [2.0]}
        assert embedder.name == "counting"

    def test_duplicate_texts_are_embedded_once(self, tmp_path):
        inner = CountingEmbedder()
        embedder = CachedEmbedder(inner, tmp_path / "c.json")

        embedder.embed(["a", "a", "b"])

        assert inner.calls == [["a", "b"]]

    def test_existing_cache_is_loaded(self, tmp_path):
        cache = tmp_path / "c.json"
        cache.write_text(json.dumps({"a": [9.0]}), encoding="utf-8")
        inner = CountingEmbedder()

        embedder = CachedEmbedder(inner, cache)

        assert embedder.embed(["a"]) == [[9.0]]
        assert inner.calls == []

    def test_corrupt_cache_is_ignored(self, tmp_path):
        cache = tmp_path / "c.json"
        cache.write_text("{깨진", encoding="utf-8")
        inner = CountingEmbedder()

        embedder = CachedEmbedder(inner, cache)

        assert embedder.embed(["a"]) == [[1.0]]
        assert inner.calls == [["a"]]


class TestBuildEmbedder:
    def test_fake(self):
        assert isinstance(build_embedder("fake", model="x"), FakeHashEmbedder)

    def test_fake_ignores_cache_path(self, tmp_path):
        embedder = build_embedder("fake", model="x", cache_path=tmp_path / "c.json")
        assert isinstance(embedder, FakeHashEmbedder)
        assert not (tmp_path / "c.json").exists()

    def test_openai_with_cache_is_wrapped(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        embedder = build_embedder("openai", model="m", cache_path=tmp_path / "c.json")
        assert isinstance(embedder, CachedEmbedder)

    def test_openai_without_key_fails(self, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        with pytest.raises(EmbedderError):
            build_embedder("openai", model="m")

    def test_unknown_name_fails(self):
        with pytest.raises(EmbedderError) as caught:
            build_embedder("sentence-transformers", model="m")
        assert "알 수 없는 임베더" in str(caught.value)


def test_path_import_is_not_needed_for_empty_texts(tmp_path: Path):
    # 캐시 경로의 부모가 없어도 첫 호출에서 만든다 (mkdir parents=True)
    embedder = CachedEmbedder(CountingEmbedder(), tmp_path / "a" / "b" / "c.json")
    assert embedder.embed(["x"]) == [[1.0]]

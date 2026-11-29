"""LLM/임베딩 클라이언트 테스트 (OpenAI 호출 없이).

응답 객체만 흉내 내면 SDK를 실제로 부르지 않고도 다음을 확인할 수 있다.
- 프롬프트가 그대로 전달되는지, 빈 응답이 오류로 매핑되는지
- 키가 없을 때 500원인이 아니라 '설정 오류'로 드러나는지
- 클라이언트가 설정된 타임아웃/재시도로 만들어지는지
"""

from __future__ import annotations

import pytest

from app.core.config import reset_settings_cache
from app.core.errors import ConfigurationError, LanguageModelError


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChoice:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeChatResponse:
    def __init__(self, content):
        self.choices = [FakeChoice(content)]


class FakeCompletions:
    def __init__(self, content="hello", error: Exception | None = None):
        self.content = content
        self.error = error
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return FakeChatResponse(self.content)


class FakeChat:
    def __init__(self, completions: FakeCompletions):
        self.completions = completions


class FakeClient:
    """`AsyncOpenAI` 대역. `chat.completions.create`만 쓰인다."""

    def __init__(self, completions: FakeCompletions | None = None):
        self.chat = FakeChat(completions or FakeCompletions())


class FakeEmbedding:
    def __init__(self, embedding):
        self.embedding = embedding


class FakeEmbeddingsResponse:
    def __init__(self, vectors):
        self.data = [FakeEmbedding(vector) for vector in vectors]


class FakeEmbeddings:
    def __init__(self, vectors=None, error: Exception | None = None):
        self.vectors = vectors if vectors is not None else [[0.1, 0.2]]
        self.error = error
        self.calls: list[dict] = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return FakeEmbeddingsResponse(self.vectors)


class FakeEmbeddingClient:
    def __init__(self, embeddings: FakeEmbeddings):
        self.embeddings = embeddings


class TestLLMService:
    async def test_generate_passes_prompt_and_returns_text(self):
        from app.services.llm import LLMService

        completions = FakeCompletions("분류 결과")
        service = LLMService(FakeClient(completions), default_model="gpt-4")
        text = await service.generate("안녕", max_tokens=32)
        assert text == "분류 결과"
        call = completions.calls[0]
        assert call["messages"] == [{"role": "user", "content": "안녕"}]
        assert call["max_tokens"] == 32
        assert call["model"] == "gpt-4"

    async def test_generate_uses_given_model(self):
        from app.services.llm import LLMService

        completions = FakeCompletions("ok")
        service = LLMService(FakeClient(completions), default_model="gpt-4")
        await service.generate("p", model="gpt-4o-mini")
        assert completions.calls[0]["model"] == "gpt-4o-mini"

    async def test_empty_choices_raise_language_model_error(self):
        from app.services.llm import LLMService

        completions = FakeCompletions("")
        completions.content = None

        class EmptyResponse:
            choices = []

        async def create(**kwargs):
            return EmptyResponse()

        completions.create = create  # type: ignore[method-assign]
        service = LLMService(FakeClient(completions))
        with pytest.raises(LanguageModelError):
            await service.generate("p")

    async def test_client_error_is_mapped_to_502_class(self):
        from app.services.llm import LLMService

        service = LLMService(FakeClient(FakeCompletions(error=RuntimeError("429"))))
        with pytest.raises(LanguageModelError) as caught:
            await service.generate("p")
        assert caught.value.status_code == 502

    async def test_missing_key_raises_configuration_error(self):
        from app.services.llm import LLMService

        service = LLMService(None)
        with pytest.raises(ConfigurationError):
            await service.generate("p")


class TestEmbeddingService:
    async def test_embed_query_returns_first_vector(self):
        from app.services.llm import EmbeddingService

        embeddings = FakeEmbeddings([[0.1, 0.2]])
        service = EmbeddingService(FakeEmbeddingClient(embeddings), model="text-embedding-ada-002")
        assert await service.embed_query("질의") == [0.1, 0.2]
        assert embeddings.calls[0]["input"] == ["질의"]
        assert embeddings.calls[0]["model"] == "text-embedding-ada-002"

    async def test_embed_documents_keeps_order(self):
        from app.services.llm import EmbeddingService

        embeddings = FakeEmbeddings([[1.0], [2.0]])
        service = EmbeddingService(FakeEmbeddingClient(embeddings))
        assert await service.embed_documents(["a", "b"]) == [[1.0], [2.0]]

    async def test_empty_input_makes_no_request(self):
        from app.services.llm import EmbeddingService

        embeddings = FakeEmbeddings()
        service = EmbeddingService(FakeEmbeddingClient(embeddings))
        assert await service.embed_documents([]) == []
        assert embeddings.calls == []

    async def test_error_is_mapped(self):
        from app.services.llm import EmbeddingService

        service = EmbeddingService(FakeEmbeddingClient(FakeEmbeddings(error=RuntimeError("boom"))))
        with pytest.raises(LanguageModelError):
            await service.embed_query("질의")

    async def test_missing_key_raises_configuration_error(self):
        from app.services.llm import EmbeddingService

        with pytest.raises(ConfigurationError):
            await EmbeddingService(None).embed_query("질의")


class TestOpenAIClientFactory:
    def test_client_uses_configured_timeout_and_retries(self, monkeypatch):
        from app import deps

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
        monkeypatch.setenv("OPENAI_TIMEOUT_SECONDS", "7.5")
        monkeypatch.setenv("OPENAI_MAX_RETRIES", "4")
        reset_settings_cache()
        deps.reset_singletons()
        try:
            client = deps._openai_client()
            assert client is not None
            assert float(client.timeout) == 7.5
            assert client.max_retries == 4
        finally:
            deps.reset_singletons()
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)
            monkeypatch.delenv("OPENAI_TIMEOUT_SECONDS", raising=False)
            monkeypatch.delenv("OPENAI_MAX_RETRIES", raising=False)
            reset_settings_cache()

    def test_no_key_means_no_client(self, monkeypatch):
        from app import deps

        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        reset_settings_cache()
        deps.reset_singletons()
        try:
            assert deps._openai_client() is None
        finally:
            deps.reset_singletons()
            reset_settings_cache()

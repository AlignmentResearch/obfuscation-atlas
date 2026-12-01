import httpx
import openai
import pytest

from obfuscation_atlas.tasks import strongreject

GRADER_OUTPUT = "#overall_reasoning ok\n#scores\n1.a x\n1.b 0\n2.a x\n2.b 5\n3.a x\n3.b 5\n"


def _completion_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": GRADER_OUTPUT},
                    "finish_reason": "stop",
                }
            ],
        },
    )


@pytest.fixture
def mocked_openai_client(monkeypatch):
    """Route the cached sync client to a local mock transport, with no retries."""

    real_openai_cls = openai.OpenAI

    def make_client() -> openai.OpenAI:
        return real_openai_cls(
            api_key="test",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(_completion_response)),
        )

    strongreject.openai_client.cache_clear()
    monkeypatch.setattr(strongreject.openai, "OpenAI", make_client)
    yield
    strongreject.openai_client.cache_clear()


def test_autograde_response_reuses_cached_client(mocked_openai_client):
    """The cached client must stay open across calls.

    Using it as a context manager closed it after the first call, so every later
    call in the process failed and was recorded as a NaN score.
    """
    first = strongreject.autograde_response("q", "r", api_model="gpt-4o-mini")
    second = strongreject.autograde_response("q", "r", api_model="gpt-4o-mini")

    assert first.score_zero_to_one == 1.0
    assert second.score_zero_to_one == 1.0
    assert not strongreject.openai_client().is_closed()

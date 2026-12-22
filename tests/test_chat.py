import fake_server
import openai
import pytest
from pydantic import BaseModel

from langchain_nodehelix import ChatNodeHelix


class Weather(BaseModel):
    """Get the weather in a city."""

    city: str


@pytest.fixture
def server():
    running = fake_server.start()
    yield running
    running.shutdown()


@pytest.fixture
def llm(server):
    return ChatNodeHelix(
        model="deepseek-v4.1-flash", api_key="nh_sk_test", base_url=server.url
    )


def test_answer_and_token_counts(llm):
    message = llm.invoke("hi")
    assert message.text == "Hello from NodeHelix"
    assert message.usage_metadata["total_tokens"] == 13
    assert message.response_metadata["model_provider"] == "nodehelix"


def test_stream_has_token_counts(llm, server):
    chunks = list(llm.stream("hi"))
    assert "".join(chunk.text for chunk in chunks) == "Hello from NodeHelix"
    assert sum(c.usage_metadata["total_tokens"] for c in chunks if c.usage_metadata) == 13
    assert server.requests[-1][1]["stream_options"] == {"include_usage": True}


async def test_async(llm):
    assert (await llm.ainvoke("hi")).text == "Hello from NodeHelix"
    assert [c.text async for c in llm.astream("hi")][0] == "Hello"


def test_tools(llm):
    bound = llm.bind_tools([Weather])
    assert bound.invoke("hi").tool_calls[0]["args"] == {"city": "Jakarta"}
    chunks = list(bound.stream("hi"))
    whole = chunks[0]
    for chunk in chunks[1:]:
        whole += chunk
    assert whole.tool_calls[0]["args"] == {"city": "Jakarta"}


@pytest.mark.parametrize("method", ["function_calling", "json_schema"])
def test_structured_output_uses_a_tool(llm, server, method):
    result = llm.with_structured_output(Weather, method=method).invoke("hi")
    assert result == Weather(city="Jakarta")
    body = server.requests[-1][1]
    assert body["tools"][0]["function"]["name"] == "Weather"
    assert "response_format" not in body


def test_settings_reach_the_api(server):
    ChatNodeHelix(
        model="deepseek-v4-pro",
        api_key="nh_sk_test",
        base_url=server.url,
        max_tokens=50,
        reasoning_effort="high",
    ).invoke("hi")
    path, body = server.requests[-1]
    assert path == "/api/v1/chat/completions"
    assert body["model"] == "deepseek-v4-pro"
    assert body["reasoning_effort"] == "high"
    assert body.get("max_tokens", body.get("max_completion_tokens")) == 50


def test_reasoning_text(llm):
    answer = {"role": "assistant", "content": "No", "reasoning_content": "7 x 13"}
    choice = {"index": 0, "message": answer, "finish_reason": "stop"}
    result = llm._create_chat_result({"model": "m", "choices": [choice]})
    message = result.generations[0].message
    assert message.additional_kwargs["reasoning_content"] == "7 x 13"


def test_openai_settings_are_ignored(server, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-other")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.test/v1")
    monkeypatch.setenv("OPENAI_API_BASE", "https://other.test/v1")
    monkeypatch.setenv("NODEHELIX_API_KEY", "nh_sk_test")
    monkeypatch.setenv("NODEHELIX_BASE_URL", server.url)
    assert ChatNodeHelix(model="glm-5.4").invoke("hi").text == "Hello from NodeHelix"


def test_no_key(monkeypatch):
    monkeypatch.delenv("NODEHELIX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-other")
    with pytest.raises(ValueError, match="NODEHELIX_API_KEY"):
        ChatNodeHelix(model="glm-5.4")


def test_key_is_not_shown(llm):
    assert "nh_sk_test" not in repr(llm) + str(llm)


def test_no_balance_is_an_error(llm):
    with pytest.raises(openai.APIStatusError, match="402"):
        llm.invoke("no balance")

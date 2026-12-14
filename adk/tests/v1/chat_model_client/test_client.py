import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from bat.v1.chat_model_client import ChatModelClient, ChatModelClientConfig

# ------------------ ChatModelClient Tests ------------------


@pytest.fixture
def mock_chat_model(monkeypatch):
    mock_model = MagicMock()
    mock_model.invoke = MagicMock(
        return_value=AIMessage(
            content="ok",
            usage_metadata={
                "input_tokens": 1,
                "output_tokens": 2,
                "total_tokens": 3,
            },
        )
    )

    def batch_side_effect(messages_list):
        # Return an AIMessage for each input message
        return [
            AIMessage(
                content=f"batch ai response #{i}",
                usage_metadata={
                    "input_tokens": 1,
                    "output_tokens": 2,
                    "total_tokens": 3,
                },
            )
            for i, _ in enumerate(messages_list, start=1)
        ]

    mock_model.batch = MagicMock(side_effect=batch_side_effect)
    monkeypatch.setattr(
        "bat.v1.chat_model_client.client.init_chat_model",
        lambda **kwargs: mock_model,
    )
    return mock_model


@pytest.fixture
def mock_chat_model_client_config():
    return ChatModelClientConfig(
        model="test-model",
        model_provider="ollama",
        base_url="http://localhost",
    )


@pytest.fixture
def client(mock_chat_model, mock_chat_model_client_config):
    return ChatModelClient(
        chat_model_config=mock_chat_model_client_config,
        system_instructions="system instructions",
    )


def test_system_instructions_type_error():
    with pytest.raises(TypeError):
        ChatModelClient(system_instructions=["Instruction 1", "Instruction 2"])


def test_validate_input_type(client):
    assert client._validate_input_type("string input")
    assert client._validate_input_type(HumanMessage("human message input"))
    assert client._validate_input_type(
        [
            ToolMessage(
                tool_call_id="id-123",
                content="tool_call_result",
            )
        ]
    )
    assert not client._validate_input_type(
        [HumanMessage("list of human message inputs")]
    )


def test_invoke_rejects_an_invalid_input_type(client):
    with pytest.raises(ValueError, match="Invalid input type"):
        client.invoke(42)


def test_build_messages_list_with_human_message(client):
    human_msg = HumanMessage("hello")
    history = [AIMessage("prev")]
    msgs = client._build_messages_list(human_msg, history)
    assert msgs[0] == client.system_instructions
    assert msgs[1] == history[0]
    assert msgs[2] == human_msg


def test_build_messages_list_with_str(client):
    msg = "hello as string"
    history = [AIMessage("prev")]
    msgs = client._build_messages_list(msg, history)
    assert msgs[0] == client.system_instructions
    assert msgs[1] == history[0]
    assert isinstance(msgs[2], HumanMessage)
    assert msgs[2].content == msg


def test_update_history(client):
    # Test with HumanMessage
    history = []
    human_msg = HumanMessage("hello from human")
    ai_msg = AIMessage("hello from ai")
    client._update_history(history, human_msg, ai_msg)
    assert history == [human_msg, ai_msg]

    # Test with list of ToolMessages
    history = []
    tool_msgs = [
        ToolMessage(tool_call_id="id1", content="tool result 1"),
        ToolMessage(tool_call_id="id2", content="tool result 2"),
    ]
    ai_msg2 = AIMessage("ai response considering tool messages")
    client._update_history(history, tool_msgs, ai_msg2)
    assert history == tool_msgs + [ai_msg2]

    # Test with string input
    history = []
    str_input = "hello as string input"
    ai_msg3 = AIMessage("ai response to string input")
    client._update_history(history, str_input, ai_msg3)
    assert history == [HumanMessage(str_input), ai_msg3]

    # Test mixed scenario: existing history
    history = [human_msg, ai_msg]
    new_human_msg = HumanMessage("new human input")
    new_ai_msg = AIMessage("new ai response")
    client._update_history(history, new_human_msg, new_ai_msg)
    assert history == [human_msg, ai_msg, new_human_msg, new_ai_msg]


def test_invoke_returns_ai_message_and_updates_history(client):
    human_msg = HumanMessage("hi")
    history = []
    response = client.invoke(human_msg, history)
    assert isinstance(response, AIMessage)
    assert history[-1] == response


def test_invoke_with_string_input(client):
    str_input = "hi"
    history = []
    response = client.invoke(str_input, history)
    assert isinstance(response, AIMessage)
    assert history[-1] == response


def test_ainvoke_awaits_the_model_and_updates_history(client, mock_chat_model):
    mock_chat_model.ainvoke = AsyncMock(return_value=AIMessage("async ok"))
    history = []
    response = asyncio.run(client.ainvoke("hi", history))
    assert response.content == "async ok"
    assert len(history) == 2 and history[-1] == response
    mock_chat_model.invoke.assert_not_called()


def test_batch_invocation(client):
    msgs = [HumanMessage("hi1"), HumanMessage("hi2")]
    responses = client.batch(msgs)
    assert len(responses) == 2
    assert all(isinstance(r, AIMessage) for r in responses)


# ------------------ Truncated output Tests ------------------

TRUNCATED = [
    {"finish_reason": "length"},
    {
        "status": "incomplete",
        "incomplete_details": {"reason": "max_output_tokens"},
    },
    {"stop_reason": "max_tokens"},
    {"done_reason": "length"},
]


@pytest.mark.parametrize("metadata", TRUNCATED)
def test_truncated_output_raises(client, mock_chat_model, metadata):
    mock_chat_model.invoke.return_value = AIMessage(
        "half an ans", response_metadata=metadata
    )
    with pytest.raises(ValueError, match="truncated"):
        client.invoke("hi")


@pytest.mark.parametrize(
    "metadata",
    [
        {"finish_reason": "stop"},
        {"status": "completed"},
        {"stop_reason": "end_turn"},
        {"done_reason": "stop"},
        {},
    ],
)
def test_complete_output_is_returned(client, mock_chat_model, metadata):
    mock_chat_model.invoke.return_value = AIMessage(
        "answer", response_metadata=metadata
    )
    assert client.invoke("hi").content == "answer"


def test_truncation_is_reported_before_the_parsing_error(client):
    response = {
        "raw": AIMessage('{"answer": "hal', response_metadata=TRUNCATED[0]),
        "parsed": None,
        "parsing_error": ValueError("invalid JSON"),
    }
    with pytest.raises(ValueError, match="truncated"):
        client._process_response(response)


def test_batch_raises_if_one_output_is_truncated(client, mock_chat_model):
    mock_chat_model.batch.side_effect = None
    mock_chat_model.batch.return_value = [
        AIMessage("answer"),
        AIMessage("half an ans", response_metadata=TRUNCATED[0]),
    ]
    with pytest.raises(ValueError, match="truncated"):
        client.batch([HumanMessage("hi1"), HumanMessage("hi2")])


# ------------------ Responses API selection Tests ------------------


@pytest.fixture
def captured_init_kwargs(monkeypatch):
    captured = {}

    def fake_init_chat_model(**kwargs):
        captured.clear()
        captured.update(kwargs)
        return MagicMock()

    monkeypatch.setattr(
        "bat.v1.chat_model_client.client.init_chat_model",
        fake_init_chat_model,
    )
    return captured


def test_openai_without_base_url_uses_responses_api(captured_init_kwargs):
    ChatModelClient(
        chat_model_config=ChatModelClientConfig(
            model="gpt-5.2",
            model_provider="openai",
        ),
    )
    assert captured_init_kwargs["use_responses_api"] is True


def test_openai_with_base_url_keeps_chat_completions(captured_init_kwargs):
    ChatModelClient(
        chat_model_config=ChatModelClientConfig(
            model="gpt-oss:20b",
            model_provider="openai",
            base_url="http://localhost:8000/v1",
        ),
    )
    assert "use_responses_api" not in captured_init_kwargs


def test_non_openai_provider_never_gets_responses_api(captured_init_kwargs):
    ChatModelClient(
        chat_model_config=ChatModelClientConfig(
            model="claude-opus-5",
            model_provider="anthropic",
        ),
    )
    assert "use_responses_api" not in captured_init_kwargs


def test_output_version_is_left_to_the_provider(captured_init_kwargs):
    ChatModelClient(
        chat_model_config=ChatModelClientConfig(
            model="gpt-5.2",
            model_provider="openai",
        ),
    )
    assert "output_version" not in captured_init_kwargs


# ------------------ Model settings Tests ------------------


@pytest.mark.parametrize(
    "provider, expected",
    [
        ("openai", {"reasoning_effort": "low", "service_tier": "flex"}),
        ("anthropic", {"reasoning_effort": "low"}),
        ("ollama", {"reasoning": "low"}),
        ("nvidia", {}),
    ],
)
def test_model_settings_are_named_per_provider(
    captured_init_kwargs, provider, expected
):
    ChatModelClient(
        chat_model_config=ChatModelClientConfig(
            model="some-model",
            model_provider=provider,
            reasoning_effort="low",
            service_tier="flex",
        ),
    )
    sent = {
        name: captured_init_kwargs[name]
        for name in ("reasoning_effort", "reasoning", "service_tier")
        if name in captured_init_kwargs
    }
    assert sent == expected


def test_unset_model_settings_are_not_sent(captured_init_kwargs):
    ChatModelClient(
        chat_model_config=ChatModelClientConfig(
            model="gpt-5.2",
            model_provider="openai",
        ),
    )
    assert "reasoning_effort" not in captured_init_kwargs
    assert "service_tier" not in captured_init_kwargs

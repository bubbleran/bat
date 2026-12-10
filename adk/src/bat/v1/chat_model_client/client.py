from typing import (
    Any,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from langchain.chat_models import init_chat_model
from langchain.chat_models.base import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import BaseTool
from pydantic import BaseModel, ValidationError
from typing_extensions import deprecated

from ...logging import create_logger
from .config import ChatModelClientConfig

logger = create_logger(__name__, "debug")

# `response_metadata` entries that providers set when the model output was
# cut off, e.g. by the output token limit.
_TRUNCATED = {
    "finish_reason": "length",  # OpenAI Chat Completions and compatible APIs
    "status": "incomplete",  # OpenAI Responses API
    "stop_reason": "max_tokens",  # Anthropic
    "done_reason": "length",  # Ollama
}


def _is_truncated(message: AIMessage) -> bool:
    """Return True if the provider marked the output as cut off."""
    return any(
        message.response_metadata.get(key) == value
        for key, value in _TRUNCATED.items()
    )


@deprecated(
    "ChatModelClient is deprecated and will be removed in the next "
    "release: use bat.init_model(config.model).",
    category=FutureWarning,
)
class ChatModelClient:
    """Client that facilitates interaction with a chat model.

    This client can be used to send user instructions to the chat model and
    receive responses.
    It supports both single and batch invocations, and can handle tool calls
    if tools are provided.

    Token usage and timing are captured through OpenTelemetry spans (the
    OpenInference auto-instrumentation of the underlying chat model), not by
    this client; see ``bat.v1.telemetry``.

    Args:
        chat_model_config (ChatModelClientConfig, optional):
            Configuration for the chat model client.
        system_instructions (str):
            System instructions to be used in the chat model.
        tools (Sequence[Dict[str, Any] | type | ... | None], optional):
            LangChain-defined tools to be used by the chat model.

    Examples:
    ```python
    config = ChatModelClientConfig.load(
        client_name="SampleClient",
    )
    client = ChatModelClient(
        chat_model_config=config,
        system_instructions="You always reply in pirate language.",
    )
    response = client.invoke(HumanMessage("What is the weather like today?"))
    ```
    """

    def __init__(
        self,
        chat_model_config: ChatModelClientConfig | None = None,
        system_instructions: str = "You are a helpful assistant.",
        tools: Sequence[
            Dict[str, Any] | type | Callable | BaseTool | None
        ] = None,
        output_schema: Optional[type[BaseModel]] = None,
    ):
        """Initialize the ChatModelClient with the given configuration, system
        instructions, and tools.

        Args:
            chat_model_config (ChatModelClientConfig, optional):
                Configuration for the chat model client. If None, it will be
                loaded from environment variables.
            system_instructions (str):
                System instructions to be used by the chat model.
            tools (Sequence[Dict[str, Any] | ... | BaseTool | None], optional):
                LangChain-defined tools to be used by the chat model.
            output_schema (type[BaseModel], optional):
                If provided, the chat model response will be parsed according
                to this Pydantic schema.
                The raw response from the chat model will be included in the
                output as well.
        Raises:
            EnvironmentError: If the chat model configuration is not provided
                and cannot be loaded from environment variables.
        """
        if not isinstance(system_instructions, str):
            raise TypeError(
                "Expected system_instructions to be of type 'str', "
                f"got {type(system_instructions)}"
            )

        self.config = (
            ChatModelClientConfig.load()
            if chat_model_config is None
            else chat_model_config
        )
        self.system_instructions = SystemMessage(system_instructions)
        self.tools = tools

        self._chat_model = init_chat_model(
            model=self.config.model,
            model_provider=self.config.model_provider,
            base_url=self.config.base_url,
            **self._extra_kwargs(),
        )
        _full_model_name = self.config.model_provider + ":" + self.config.model
        client_name = self.config.client_name or ""
        logger.info(
            f"ChatModelClient {client_name} initialized with: "
            f"model={_full_model_name}, #tools={len(self.tools or [])}"
        )
        if self.tools:
            self._chat_model = self._chat_model.bind_tools(self.tools)

        if output_schema:
            if not isinstance(output_schema, type) or not issubclass(
                output_schema, BaseModel
            ):
                raise TypeError(
                    f"Expected output_schema {output_schema} "
                    "to extend pydantic BaseModel"
                )
            self.output_schema = output_schema
            self._chat_model = self._chat_model.with_structured_output(
                schema=output_schema,
                include_raw=True,
            )
        else:
            self.output_schema = AIMessage

    def _extra_kwargs(self) -> Dict[str, Any]:
        """Extra `init_chat_model` arguments for the configured provider."""
        kwargs: Dict[str, Any] = {}
        # OpenAI's own endpoint (no base_url) uses the Responses API.
        if (
            self.config.model_provider == "openai"
            and self.config.base_url is None
        ):
            kwargs["use_responses_api"] = True
        kwargs.update(self._reasoning_effort_kwargs())
        kwargs.update(self._service_tier_kwargs())
        return kwargs

    def _reasoning_effort_kwargs(self) -> Dict[str, Any]:
        """`init_chat_model` arguments for the configured reasoning effort."""
        kwargs: Dict[str, Any] = {}
        effort = self.config.reasoning_effort
        if effort is not None:
            match self.config.model_provider:
                case "anthropic" | "openai":
                    kwargs["reasoning_effort"] = effort
                case "ollama":
                    kwargs["reasoning"] = effort
                case _:
                    logger.warning(
                        "reasoning_effort is not supported for provider "
                        f"{self.config.model_provider}: ignored."
                    )
        return kwargs

    def _service_tier_kwargs(self) -> Dict[str, Any]:
        """`init_chat_model` arguments for the configured service tier."""
        kwargs: Dict[str, Any] = {}
        tier = self.config.service_tier
        if tier is not None:
            match self.config.model_provider:
                case "openai":
                    kwargs["service_tier"] = tier
                case _:
                    logger.warning(
                        "service_tier is not supported for provider "
                        f"{self.config.model_provider}: ignored."
                    )
        return kwargs

    @property
    def chat_model(self) -> BaseChatModel:
        """
        The chat model instance configured with the provided model and tools.
        """
        return self._chat_model

    @classmethod
    def _validate_input_type(
        cls,
        input: str | HumanMessage | List[ToolMessage],
    ):
        """Validate the input for the invoke and stream method."""
        if isinstance(input, str):
            return True
        if isinstance(input, HumanMessage):
            return True
        return bool(
            isinstance(input, list)
            and all(isinstance(msg, ToolMessage) for msg in input)
        )

    def _build_messages_list(
        self,
        input: str | HumanMessage | List[ToolMessage],
        history: Optional[List[BaseMessage]] = None,
    ) -> List[BaseMessage]:
        """Build the messages list for the chat model.

        The system instructions are always included as the first message.
        - If `history` is provided, it is prepended to the messages list.
        - If the `input` is a `str`, it is converted to a `HumanMessage`
            andappended to the messages list.
        - If the `input` is a `HumanMessage`, it is appended to the messages
            list.
        - If the `input` is a list of `ToolMessage`, they are appended to the
            messages list.

        Returns:
            List[BaseMessage]: List of messages to be sent to the chat model.
        """
        messages = [self.system_instructions]
        if history:
            messages += history
        if isinstance(input, str):
            messages.append(HumanMessage(input))
        elif isinstance(input, HumanMessage):
            messages.append(input)
        else:
            messages += input
        return messages

    def _update_history(
        self,
        history: List[BaseMessage],
        input: str | HumanMessage | List[ToolMessage],
        response: AIMessage,
    ) -> None:
        """Update the history **in-place** with the input and response.

        If input is a HumanMessage, it is appended directly.
        If input is a list of ToolMessages, they are appended to the history.
        The response is always appended to the history.
        """
        if isinstance(input, str):
            history.append(HumanMessage(input))
        elif isinstance(input, HumanMessage):
            history.append(input)
        else:
            history += input
        history.append(response)

    def _process_response(
        self,
        response: AIMessage | Dict[str, Any],
    ) -> Tuple[AIMessage, Any]:
        """
        Process the response from the chat model, checking for its type and
            parsing it according to the output schema if provided.

        Args:
            response (AIMessage | Dict[str, Any]): The response from the
                chat model.

        Returns:
            Tuple[AIMessage, Any]: A tuple containing the processed AIMessage
                and the parsed output.

        Raises:
            ValueError: If the response is not of the expected type, if the
                output was truncated, or if there is an error parsing the
                response according to the output schema.
            KeyError: If the expected keys are not found in the response when
                the output schema is used.
            ValidationError: If the parsed response does not conform to the
                output schema.
        """
        if not isinstance(response, AIMessage) and not isinstance(
            response, Dict
        ):
            raise ValueError(
                "Expected AIMessage or dict after invocation of chat model, "
                f"got {type(response)}, value={response}"
            )
        if isinstance(response, AIMessage):
            if _is_truncated(response):
                raise ValueError("Model output truncated.")
            return response, response.model_copy()
        for key in ["raw", "parsed", "parsing_error"]:
            if key not in response:
                raise KeyError(
                    f"Key '{key}' not in response of chat model invoke"
                )
        raw: AIMessage = response["raw"]
        if _is_truncated(raw):
            raise ValueError("Model output truncated.")
        parsed = response["parsed"]
        parsing_error = response["parsing_error"]
        if parsing_error is not None:
            raise ValueError(
                "Error parsing chat model response into the "
                f"output schema {self.output_schema}: "
                f"{parsing_error}. Raw response: {raw}"
            )
        try:
            parsed_obj = self.output_schema.model_validate(parsed)
        except ValidationError as e:
            raise e
        return raw, parsed_obj

    def invoke(
        self,
        input: str | HumanMessage | List[ToolMessage],
        history: Optional[List[BaseMessage]] = None,
    ) -> Union[AIMessage, Any]:
        """Invoke the chat model with user instructions or tool call results.

        If the `history` is provided, it will be prepended to the input message.
        This method modifies the `history` in-place to include the input and
        output messages.

        Parameters:
            input (str | HumanMessage | List[ToolMessage]): The user input or
                tool call results to process.
            history (Optional[List[BaseMessage]]): Optional history of messages.

        Returns:
            AIMessage | Any: The response from the chat model.
        Raises:
            ValueError: If the input/output type is invalid, if the output was
                truncated, or if there is an error parsing the response
                according to the output schema.
            KeyError: If the expected keys are not found in the response when
                the output schema is used.
            ValidationError: If the parsed response does not conform to the
                output schema.
        """
        response = self._chat_model.invoke(
            self._prepare_messages(input, history)
        )
        return self._record_response(response, input, history)

    async def ainvoke(
        self,
        input: str | HumanMessage | List[ToolMessage],
        history: Optional[List[BaseMessage]] = None,
    ) -> Union[AIMessage, Any]:
        """Asynchronous `invoke`: same arguments, result, errors and history
        update, but it awaits the chat model instead of blocking the event
        loop."""
        response = await self._chat_model.ainvoke(
            self._prepare_messages(input, history)
        )
        return self._record_response(response, input, history)

    def _prepare_messages(
        self,
        input: str | HumanMessage | List[ToolMessage],
        history: Optional[List[BaseMessage]],
    ) -> List[BaseMessage]:
        if not self._validate_input_type(input):
            raise ValueError(
                f"Invalid input type: {type(input)}. "
                "Expected str, HumanMessage or List[ToolMessage]."
            )
        return self._build_messages_list(input, history)

    def _record_response(
        self,
        response: Any,
        input: str | HumanMessage | List[ToolMessage],
        history: Optional[List[BaseMessage]],
    ) -> Union[AIMessage, Any]:
        r_for_history, r_to_return = self._process_response(response)
        if history is not None:
            self._update_history(history, input, r_for_history)
        return r_to_return

    def batch(
        self,
        inputs: List[HumanMessage],
        history: Optional[List[BaseMessage]] = None,
    ) -> List[AIMessage]:
        """Batch process multiple human messages in batch.

        If the `history` is provided, it will be prepended to each input
        message.
        This method does NOT modify the `history` in-place.

        Parameters:
            inputs (List[HumanMessage]): List of user inputs to process.
            history (Optional[List[BaseMessage]]): Optional history of messages.

        Returns:
            List[AIMessage]: List of responses from the chat model for each
                input.
        Raises:
            ValueError: If the input type is invalid, if the response from
                the chat model is not an AIMessage, or if an output was
                truncated.
        """
        if not all([self._validate_input_type(input) for input in inputs]):
            types = [type(input) for input in inputs]
            raise ValueError(
                f"Invalid input type in batch: {types}. Expected HumanMessage."
            )
        full_history = (
            [self.system_instructions] + history
            if history
            else [self.system_instructions]
        )
        messages = [full_history + [input] for input in inputs]
        responses = self._chat_model.batch(messages)
        if not all(isinstance(response, AIMessage) for response in responses):
            raise ValueError(
                "Expected all responses to be AIMessage instances after batch "
                "invocation of chat model."
            )
        if any(_is_truncated(response) for response in responses):
            raise ValueError("Model output truncated.")
        return responses

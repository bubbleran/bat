from typing import Any, Dict, List, Literal, Optional, Type

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolCall,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START
from langgraph.prebuilt import ToolNode
from pydantic import ValidationError
from typing_extensions import AsyncIterable, deprecated, override

from ...logging import create_logger
from ..agent.config import AgentConfig
from ..agent.state import AgentState
from ..chat_model_client import ChatModelClient
from .prebuilt_workflow import PrebuiltWorkflow

logger = create_logger(__name__, level="debug")


@deprecated(
    "ReActLoop is deprecated and will be removed in the next release: use "
    "langchain.agents.create_agent.",
    category=FutureWarning,
)
class ReActLoop(PrebuiltWorkflow):
    """ReActLoop implements a ReAct-style loop using a ChatModelClient with
    associated tools.

    The available tools must be registered in the ChatModelClient used to
    create the ReActLoop. The loop continues until the chat model produces a
    final answer without any tool calls.

    Args
    -------
        config (AgentConfig): Configuration for the agent.
        StateType (Type[AgentState]): The AgentState schema used in the loop.
        loop_name (str): The name of the loop.
        chat_model_client (ChatModelClient): The chat model client to use.
        input_key (str, optional): A key pointing to a string or HumanMessage
            in the state. Defaults to "input".
            The value at this key is used as input to the ChatModelClient on
            the first call of the loop.
        output_key (str, optional): A key pointing to a string in the state.
            Defaults to "output".
            The value at this key is set to the final answer from the
            ChatModelClient when the loop completes.
        messages_key (str, optional): A key pointing to a List[BaseMessage]
            in the state. Defaults to None.
            If provided, the value at this key is used as the conversation
            history for the ChatModelClient.
            The conversation history is updated **in-place** with each response
            from the ChatModelClient.
        status_key (str, optional): A key pointing to a string in the state.
            Defaults to None.
            If provided, the value at this key is updated with the current
            status of the loop.
            Useful to beautify the streamed output of the loop.
        tool_call_policy ("parallel" | "sequential", optional): How a turn
            asking for several tools is executed. Defaults to "parallel",
            which is the behaviour of every earlier release: the ToolNode runs
            them together on one snapshot of the state.
            "sequential" executes them one at a time, each on the state the
            previous one left. Required by any loop whose tools write state
            through ``Command``: siblings in one step cannot see each other,
            and LangGraph rejects two writes to the same key in a single step.
            It costs no extra model call — the request is not split, only its
            execution.

    Example
    -------
    ```python
    from typing import List, Optional

    from bat.v1.agent import AgentConfig, AgentGraph, AgentState
    from bat.v1.chat_model_client import ChatModelClient
    from bat.v1.prebuilt import ReActLoop
    from langchain.tools import tool
    from langchain_core.messages import BaseMessage

    class RNGClient(ChatModelClient):
        ...

    class RNGAgentState(AgentState):
        user_input: str
        model_output: str
        conversation_history: List[BaseMessage] = []
        agent_status: Optional[str] = None
        ...

    @tool
    def generate_random_numbers(min: int, max: int, n: int) -> str:
        ""\"Generate n random numbers between min and max (inclusive).""\"
        ...

    class RNGAgentGraph(AgentGraph):
        def setup(self, config: AgentConfig) -> None:
            self.rng_client = RNGClient(tools=[generate_random_numbers])
            self.rng_loop = ReActLoop(
                config=config,
                StateType=RNGAgentState,
                loop_name="rng_loop",
                chat_model_client=self.rng_client,
                input_key="user_input",
                output_key="model_output",
                messages_key="conversation_history",
                status_key="agent_status",
            )
            ...
            self.graph_builder.add_node("rng_loop", self.rng_loop.as_runnable())
    ```
    """

    def __init__(
        self,
        config: AgentConfig,
        StateType: Type[AgentState],
        loop_name: str,
        chat_model_client: ChatModelClient,
        input_key: str = "input",
        output_key: str = "output",
        messages_key: Optional[str] = None,
        status_key: Optional[str] = None,
        tool_call_policy: Literal["parallel", "sequential"] = "parallel",
    ) -> None:
        """Initialize the ReActLoop with the given configuration and
        parameters.

        Args:
            config (AgentConfig): Configuration for the agent.
            StateType (Type[AgentState]): The AgentState schema used in the
                loop.
            loop_name (str): The name of the loop.
            chat_model_client (ChatModelClient): The chat model client to use.
            input_key (str, optional): A key pointing to a string or
                HumanMessage in the state. Defaults to "input". The value at
                this key is used as input to the ChatModelClient on the first
                call of the loop.
            output_key (str, optional): A key pointing to a string in the
                state. Defaults to "output". The value at this key is set to
                the final answer from the ChatModelClient when the loop
                completes.
            messages_key (str, optional): A key pointing to a List[BaseMessage]
                in the state. Defaults to None. If provided, the value at this
                key is used as the conversation history for the
                ChatModelClient. The conversation history is updated
                **in-place** with each response from the ChatModelClient.
            status_key (str, optional): A key pointing to a string in the
                state. Defaults to None. If provided, the value at this key is
                updated with the current status of the loop. Useful to beautify
                the streamed output of the loop.
            tool_call_policy ("parallel" | "sequential", optional): How a turn
                asking for several tools is executed. Defaults to "parallel":
                the ToolNode runs them together on one snapshot of the state.
                "sequential" executes them one at a time, each on the state
                the previous one left. Required by any loop whose tools write
                state through ``Command``.
        """

        keys = [
            input_key,
            output_key,
            status_key,
            messages_key,
        ]
        for key in keys:
            if key is not None and key not in StateType.model_fields:
                logger.error(
                    f"key '{key}' not available in the provided AgentState type"
                    f"'{StateType.__name__}'"
                )
                raise KeyError(
                    f"key '{key}' not available in the provided AgentState type"
                    f"'{StateType.__name__}'"
                )

        super().__init__(
            config=config,
            StateType=StateType,
            loop_name=loop_name,
            chat_model_client=chat_model_client,
            input_key=input_key,
            output_key=output_key,
            messages_key=messages_key,
            status_key=status_key,
            tool_call_policy=tool_call_policy,
        )

    @override
    def _setup(
        self,
        loop_name: str,
        chat_model_client: ChatModelClient,
        input_key: str = "input",
        output_key: str = "output",
        messages_key: Optional[str] = None,
        status_key: Optional[str] = None,
        tool_call_policy: Literal["parallel", "sequential"] = "parallel",
    ) -> None:
        self.loop_name = loop_name
        self.chat_model_client = chat_model_client
        self.input_key = input_key
        self.output_key = output_key
        self.messages_key = messages_key
        self.status_key = status_key
        self._internal_messages_key = messages_key or f"{loop_name}.messages"
        self._internal_final_response_key = f"{loop_name}.final_response"
        self._internal_trace_key = f"{loop_name}.trace.tool_calls"
        self.tool_call_policy = tool_call_policy
        self._pending_key: str = f"{loop_name}.pending_tool_calls"
        self._results_key: str = f"{loop_name}.tool_results"

        sequential: bool = tool_call_policy == "sequential"
        first_stop: str = "serialize" if sequential else "tools"

        def _tools_or_cleanup(state: Type[AgentState]) -> str:
            if state.bat_buffer:
                return first_stop
            return "cleanup"

        def _serialize(state: Type[AgentState]) -> Type[AgentState]:
            """Hand the ToolNode ONE call, and keep the rest for later.

            A model may ask for several tools in one turn, and a ToolNode runs
            them together on a single snapshot of the state. A tool that writes
            state through ``Command`` therefore cannot see what its sibling
            did, and LangGraph refuses two writes to one key in one step
            outright.

            Splitting the EXECUTION rather than asking the model to split the
            REQUEST needs no provider flag and no cooperation from the model:
            each pass through the tools node is its own LangGraph step, so an
            update lands before the next call starts.
            """

            extra: Dict[str, Any] = state.bat_extra
            pending: Optional[List[ToolCall]] = extra.get(self._pending_key)
            if pending is None:
                pending = list(
                    getattr(state.bat_buffer[-1], "tool_calls", None) or []
                )
                extra[self._results_key] = []
            else:
                results: List[BaseMessage] = list(
                    extra.get(self._results_key) or []
                ) + list(state.bat_buffer)
                extra[self._results_key] = results
            if pending:
                call: ToolCall = pending[0]
                rest: List[ToolCall] = pending[1:]
                extra[self._pending_key] = rest
                state.bat_buffer = [AIMessage(content="", tool_calls=[call])]
            else:
                extra.pop(self._pending_key, None)
                state.bat_buffer = extra.pop(self._results_key, [])
            return state

        def _run_or_return(state: Type[AgentState]) -> str:
            pending: Optional[List[ToolCall]] = state.bat_extra.get(
                self._pending_key
            )
            return "tools" if pending is not None else "llm"

        self.graph_builder.add_node("prepare", self._prepare_for_loop)
        self.graph_builder.add_node("llm", self._llm)
        self.graph_builder.add_node(
            "tools",
            ToolNode(
                tools=chat_model_client.tools,
                messages_key="bat_buffer",
            ),
        )
        self.graph_builder.add_node("cleanup", self._cleanup_after_loop)

        self.graph_builder.add_edge(START, "prepare")
        self.graph_builder.add_edge("prepare", "llm")
        self.graph_builder.add_conditional_edges(
            "llm",
            _tools_or_cleanup,
            {first_stop: first_stop, "cleanup": "cleanup"},
        )
        if sequential:
            self.graph_builder.add_node("serialize", _serialize)
            self.graph_builder.add_conditional_edges(
                "serialize", _run_or_return, {"tools": "tools", "llm": "llm"}
            )
            self.graph_builder.add_edge("tools", "serialize")
        else:
            self.graph_builder.add_edge("tools", "llm")
        self.graph_builder.add_edge("cleanup", END)

    @override
    async def _astream(
        self,
        state: Type[AgentState],
        config: RunnableConfig,
    ) -> AsyncIterable[Type[AgentState]]:
        """Streams the ReAct loop for a single AgentState instance.

        Args:
            state (Type[AgentState]): The initial state for the loop.
            config (RunnableConfig): The runnable configuration.

        Yields:
            Type[AgentState]: The updated state after each step in the loop.

        Raises:
            ValueError: If the input_key or output_key is not found in the
                state, or if the input_key does not point to a string or
                HumanMessage, or if the messages_key (if provided) does not
                point to a List[BaseMessage].
        """
        state_dict = state.model_dump()
        if self.input_key not in state_dict:
            raise ValueError(
                f"Input key '{self.input_key}' not found in state."
            )
        if self.output_key not in state_dict:
            raise ValueError(
                f"Output key '{self.output_key}' not found in state."
            )
        if self.messages_key and self.messages_key not in state_dict:
            raise ValueError(
                f"Messages key '{self.messages_key}' not found in state."
            )

        input = state_dict[self.input_key]
        if not isinstance(input, str) and not isinstance(input, HumanMessage):
            raise ValueError(
                f"Key '{self.input_key}' should be a string or HumanMessage."
                f"Got {type(input)} instead."
            )

        messages = state_dict[self.messages_key] if self.messages_key else []
        if not isinstance(messages, List):
            raise ValueError(
                f"Key '{self.messages_key}' should be a List[BaseMessage]."
                f"Got {type(messages)} instead."
            )
        for msg in messages:
            try:
                BaseMessage.model_validate(msg)
            except ValidationError as e:
                raise ValueError(
                    f"Key '{self.messages_key}' should be a List[BaseMessage]."
                    f"Got {type(msg)} instead."
                ) from e

        stream = self.graph.astream(state, config)
        async for item in stream:
            state_item = self.StateType.model_validate(item)
            yield state_item

    def _prepare_for_loop(
        self,
        state: Type[AgentState],
    ) -> Type[AgentState]:
        """Prepares the state for entering the ReAct loop.
        Initializes the conversation history and buffer, and updates the status
        if a status_key is provided. The buffer is used to hold AI/Tool Messages
        between iterations of the loop.
        """
        logger.debug(f"Node `{self.loop_name}.prepare_for_loop`: invoked")
        if self.messages_key:
            state.bat_extra[self._internal_messages_key] = getattr(
                state, self.messages_key
            )
        else:
            state.bat_extra[self._internal_messages_key] = []
        state.bat_extra[self._internal_trace_key] = []
        state.bat_buffer = []
        if self.status_key:
            state = state.model_copy(update={self.status_key: "Calling LLM..."})
        logger.debug(f"Node `{self.loop_name}.prepare_for_loop`: prepared")
        return state

    async def _llm(
        self,
        state: Type[AgentState],
    ) -> AsyncIterable[Type[AgentState]]:
        """Invokes the chat model client with the current input and conversation
        history.
        - If the buffer is non-empty, it is used as input instead of the
        input_key from the state and then cleared.
        - If the chat model produces tool calls, they are added to the buffer
        for processing in the ToolNode.
        - If the chat model produces tool calls that cannot be parsed, a
        ValueError is raised.
        - If a status_key is provided, the status is updated to reflect the
        current operation.
        """
        logger.debug(f"Node `{self.loop_name}.llm`: invoked")
        tool_messages = state.bat_buffer
        state.bat_buffer = []
        if self.status_key:
            state = state.model_copy(
                update={
                    self.status_key: "Calling LLM...",
                }
            )
            yield state
        try:
            input = tool_messages or (
                HumanMessage(state_input)
                if isinstance(
                    (state_input := getattr(state, self.input_key)), str
                )
                else state_input
            )
            response = await self.chat_model_client.ainvoke(
                input=input,
                history=state.bat_extra[self._internal_messages_key],
            )
        except Exception as e:
            raise RuntimeError(f"Error invoking chat model client: {e}") from e
        if response.invalid_tool_calls:
            names = [call["name"] for call in response.invalid_tool_calls]
            raise ValueError(f"Model returned invalid tool calls: {names}")
        if response.tool_calls:
            tool_calls = list(response.tool_calls)
            state.bat_extra[self._internal_trace_key].extend(tool_calls)
            tool_names = [
                tool_call.get("name", "") for tool_call in response.tool_calls
            ]
            state.bat_buffer = [response]
            if self.status_key:
                status_msg = f"Calling tools: {', '.join(tool_names)}"
                state = state.model_copy(update={self.status_key: status_msg})
        else:
            state.bat_extra[self._internal_final_response_key] = response.text
        logger.debug(f"Node `{self.loop_name}.llm`: completed")
        yield state

    def _cleanup_after_loop(
        self,
        state: Type[AgentState],
    ) -> Type[AgentState]:
        """Cleans up the state after exiting the ReAct loop.
        Restores the conversation history from the internal key to the
        messages_key in the state and removes the internal key from the
        `bat_extra` dictionary in the state.
        """
        logger.debug(f"Node `{self.loop_name}.cleanup`: invoked")
        state = state.model_copy(
            update={
                self.messages_key: state.bat_extra[self._internal_messages_key],
                self.output_key: state.bat_extra[
                    self._internal_final_response_key
                ],
            }
        )
        if self._internal_messages_key in state.bat_extra:
            del state.bat_extra[self._internal_messages_key]
        if self._internal_trace_key in state.bat_extra:
            del state.bat_extra[self._internal_trace_key]
        del state.bat_extra[self._internal_final_response_key]
        logger.debug(f"Node `{self.loop_name}.cleanup`: completed")
        return state

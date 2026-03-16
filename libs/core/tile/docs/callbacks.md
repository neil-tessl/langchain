# Callbacks & Tracing

The callback system provides lifecycle hooks for monitoring, logging, and tracing LangChain operations. Callbacks are fired during invocations of chains, models, tools, and retrievers.

## Capabilities

### BaseCallbackHandler

The base class for all synchronous callback handlers.

```python { .api }
class BaseCallbackHandler:
    """Base for all sync callback handlers.

    Fields:
        raise_error: bool = False - If True, exceptions in callbacks are raised.
        run_inline: bool = False - If True, callback runs in the same thread.
        ignore_llm: bool = False - Ignore LLM events.
        ignore_chain: bool = False - Ignore chain events.
        ignore_agent: bool = False - Ignore agent events.
        ignore_retriever: bool = False - Ignore retriever events.
        ignore_chat_model: bool = False - Ignore chat model events.
        ignore_custom_event: bool = False - Ignore custom events.
    """

    # LLM / Chat Model events:
    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at start of LLM call with string prompts."""

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at start of chat model call with message lists."""

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called for each new streaming token from an LLM."""

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at end of LLM call with the full response."""

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when LLM call raises an exception."""

    # Chain events:
    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at start of a chain execution."""

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at end of a chain execution."""

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when a chain raises an exception."""

    # Tool events:
    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at start of a tool execution."""

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at end of tool execution."""

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when a tool raises an exception."""

    # Agent events:
    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when an agent takes an action."""

    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when an agent finishes."""

    # Retriever events:
    def on_retriever_start(
        self,
        serialized: dict[str, Any],
        query: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at start of retriever execution."""

    def on_retriever_end(
        self,
        documents: Sequence[Document],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called at end of retriever execution with returned documents."""

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when retriever raises an exception."""

    # Custom events:
    def on_custom_event(
        self,
        name: str,
        data: Any,
        *,
        run_id: UUID,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """Called when a custom event is dispatched via dispatch_custom_event."""


class AsyncCallbackHandler(BaseCallbackHandler):
    """Async callback handler. Override the same methods as BaseCallbackHandler
    but as async methods."""

    async def on_llm_start(self, serialized, prompts, *, run_id, **kwargs) -> None: ...
    async def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs) -> None: ...
    async def on_llm_new_token(self, token, *, run_id, **kwargs) -> None: ...
    async def on_llm_end(self, response, *, run_id, **kwargs) -> None: ...
    async def on_llm_error(self, error, *, run_id, **kwargs) -> None: ...
    async def on_chain_start(self, serialized, inputs, *, run_id, **kwargs) -> None: ...
    async def on_chain_end(self, outputs, *, run_id, **kwargs) -> None: ...
    async def on_chain_error(self, error, *, run_id, **kwargs) -> None: ...
    async def on_tool_start(self, serialized, input_str, *, run_id, **kwargs) -> None: ...
    async def on_tool_end(self, output, *, run_id, **kwargs) -> None: ...
    async def on_tool_error(self, error, *, run_id, **kwargs) -> None: ...
    async def on_agent_action(self, action, *, run_id, **kwargs) -> None: ...
    async def on_agent_finish(self, finish, *, run_id, **kwargs) -> None: ...
    async def on_retriever_start(self, serialized, query, *, run_id, **kwargs) -> None: ...
    async def on_retriever_end(self, documents, *, run_id, **kwargs) -> None: ...
    async def on_retriever_error(self, error, *, run_id, **kwargs) -> None: ...
    async def on_custom_event(self, name, data, *, run_id, **kwargs) -> None: ...
```

**Creating a custom callback handler:**

```python
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult

class TokenCounterCallback(BaseCallbackHandler):
    total_tokens: int = 0

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        if response.llm_output and "token_usage" in response.llm_output:
            self.total_tokens += response.llm_output["token_usage"].get("total_tokens", 0)

counter = TokenCounterCallback()
result = chain.invoke(input, config={"callbacks": [counter]})
print(f"Used {counter.total_tokens} tokens")
```

### Type Alias

```python { .api }
Callbacks = list[BaseCallbackHandler | type[BaseCallbackHandler]] | BaseCallbackManager | None
```

### Callback Managers

Manage collections of callback handlers and dispatch events.

```python { .api }
class CallbackManager(BaseCallbackManager):
    """Manages and dispatches to a collection of sync callback handlers.

    Constructor:
        CallbackManager(handlers: list[BaseCallbackHandler], ...)

    Note: `ignore_chain`, `ignore_llm`, `ignore_agent`, etc. flags on BaseCallbackHandler
    must be set at the class level (via subclassing), not as instance attributes.

    Methods:
        add_handler(handler, inherit=True) -> None
        remove_handler(handler) -> None
        set_handlers(handlers, inherit=True) -> None
        add_tags(tags, inherit=True) -> None
        remove_tags(tags) -> None
        on_llm_start(serialized, prompts, ...) -> list[CallbackManagerForLLMRun]
        on_chat_model_start(serialized, messages, ...) -> list[CallbackManagerForLLMRun]
        on_chain_start(serialized, inputs, ...) -> CallbackManagerForChainRun
        on_tool_start(serialized, input_str, ...) -> CallbackManagerForToolRun
        on_retriever_start(serialized, query, ...) -> CallbackManagerForRetrieverRun
    """


class AsyncCallbackManager(BaseCallbackManager):
    """Manages and dispatches to async callback handlers.

    Methods same as CallbackManager but async-prefixed (aon_llm_start, etc.)
    """
```

### Run Managers

Used internally by LangChain to fire lifecycle events during runs.

```python { .api }
class CallbackManagerForLLMRun(RunManager):
    """Run manager for an active LLM run."""

    def on_llm_new_token(
        self,
        token: str,
        *,
        chunk: GenerationChunk | ChatGenerationChunk | None = None,
        **kwargs: Any,
    ) -> None:
        """Fire on_llm_new_token event to all handlers."""

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Fire on_llm_end event."""

    def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
        """Fire on_llm_error event."""


class AsyncCallbackManagerForLLMRun(AsyncRunManager):
    """Async run manager for an LLM run."""
    async def on_llm_new_token(self, token: str, ...) -> None: ...
    async def on_llm_end(self, response: LLMResult, ...) -> None: ...
    async def on_llm_error(self, error: BaseException, ...) -> None: ...


class CallbackManagerForChainRun(ParentRunManager):
    """Run manager for an active chain run."""
    def on_chain_end(self, outputs: dict | Any, **kwargs: Any) -> None: ...
    def on_chain_error(self, error: BaseException, **kwargs: Any) -> None: ...
    def on_agent_action(self, action: AgentAction, **kwargs: Any) -> None: ...
    def on_agent_finish(self, finish: AgentFinish, **kwargs: Any) -> None: ...


class AsyncCallbackManagerForChainRun(AsyncParentRunManager):
    async def on_chain_end(self, outputs: dict | Any, **kwargs) -> None: ...
    async def on_chain_error(self, error: BaseException, **kwargs) -> None: ...
    async def on_agent_action(self, action: AgentAction, **kwargs) -> None: ...
    async def on_agent_finish(self, finish: AgentFinish, **kwargs) -> None: ...


class CallbackManagerForToolRun(ParentRunManager):
    def on_tool_end(self, output: Any, **kwargs: Any) -> None: ...
    def on_tool_error(self, error: BaseException, **kwargs: Any) -> None: ...

class AsyncCallbackManagerForToolRun(AsyncParentRunManager):
    async def on_tool_end(self, output: Any, **kwargs) -> None: ...
    async def on_tool_error(self, error: BaseException, **kwargs) -> None: ...


class CallbackManagerForRetrieverRun(ParentRunManager):
    def on_retriever_end(self, documents: Sequence[Document], **kwargs: Any) -> None: ...
    def on_retriever_error(self, error: BaseException, **kwargs: Any) -> None: ...

class AsyncCallbackManagerForRetrieverRun(AsyncParentRunManager):
    async def on_retriever_end(self, documents: Sequence[Document], **kwargs) -> None: ...
    async def on_retriever_error(self, error: BaseException, **kwargs) -> None: ...


class CallbackManagerForChainGroup(CallbackManagerForChainRun):
    """Manager for a group of chains (used in parallel execution)."""

class AsyncCallbackManagerForChainGroup(AsyncCallbackManagerForChainRun): ...

class RunManager:
    """Base run manager with run_id, tags, metadata."""
    run_id: UUID
    handlers: list[BaseCallbackHandler]
    inheritable_handlers: list[BaseCallbackHandler]
    tags: list[str]
    metadata: dict

class AsyncRunManager(RunManager): ...
class ParentRunManager(RunManager): ...
class AsyncParentRunManager(AsyncRunManager): ...
class BaseRunManager: ...
```

### Built-in Callback Handlers

```python { .api }
class FileCallbackHandler(BaseCallbackHandler):
    """Writes chain/LLM events to a file.

    Args:
        filename: str - Path to the output file.
        mode: str = "a" - File open mode.
        color: str | None - Color for output.
    """

class StdOutCallbackHandler(BaseCallbackHandler):
    """Prints chain inputs/outputs to stdout.

    Args:
        color: str | None - Color for output.
    """

class StreamingStdOutCallbackHandler(BaseCallbackHandler):
    """Streams LLM tokens to stdout as they're generated.

    Use with streaming-enabled LLMs.
    """

class UsageMetadataCallbackHandler(BaseCallbackHandler):
    """Accumulates token usage metadata across all LLM calls.

    Attributes:
        usage_metadata: dict[str, UsageMetadata] - Map of run_id to usage.
    """
    usage_metadata: dict[str, UsageMetadata]
```

### Custom Events

```python { .api }
def dispatch_custom_event(
    name: str,
    data: Any,
    *,
    config: RunnableConfig | None = None,
) -> None:
    """Dispatch a custom event from within a Runnable.

    Call from inside a Runnable's invoke/stream method to emit custom events.
    These events appear in astream_events() with event type "on_custom_event".

    Args:
        name: Event name.
        data: Event data (ideally JSON-serializable).
        config: RunnableConfig (auto-detected from context if not provided).
    """

async def adispatch_custom_event(
    name: str,
    data: Any,
    *,
    config: RunnableConfig | None = None,
) -> None:
    """Async version of dispatch_custom_event."""

def get_usage_metadata_callback() -> contextmanager:
    """Context manager that captures token usage from all LLM calls.

    Returns:
        A context manager that yields a UsageMetadataCallbackHandler.
        The handler accumulates usage_metadata during the context.

    Example:
        with get_usage_metadata_callback() as cb:
            result = chain.invoke(input)
        print(cb.usage_metadata)
    """
```

```python
from langchain_core.callbacks import get_usage_metadata_callback

with get_usage_metadata_callback() as cb:
    result = chain.invoke({"question": "What is LangChain?"})
# Access accumulated usage
for run_id, usage in cb.usage_metadata.items():
    print(f"Run {run_id}: {usage['total_tokens']} tokens")
```

### Tracers

Tracers are callback handlers that record run data for observability.

```python { .api }
class BaseTracer(BaseCallbackHandler, ABC):
    """Abstract tracer that builds a tree of Run objects.

    Handles all standard callback events and builds a complete run tree.
    Subclasses implement _persist_run() to store the completed tree.
    """

    def _persist_run(self, run: Run) -> None:
        """Called when a root run completes. Store the run data here."""


class LangChainTracer(BaseTracer):
    """Tracer that sends runs to LangSmith.

    Fields:
        project_name: str | None - LangSmith project name.
        client: Any | None - LangSmith client.
        tags: list[str] | None - Tags to add to all runs.
        example_id: UUID | None - ID for dataset example tracing.
        ignore_chain: bool - Ignore chain events.
    """

    project_name: str | None = None


class ConsoleCallbackHandler(BaseTracer):
    """Tracer that prints run info to the console (stderr)."""


class EvaluatorCallbackHandler(BaseTracer):
    """Tracer that runs evaluators on completed runs."""


class LogStreamCallbackHandler(BaseTracer):
    """Callback handler for log streaming (used by astream_log)."""
```

### Run Schema

```python { .api }
class Run(BaseModel):
    """Schema for a single traced run.

    Fields:
        id: UUID
        name: str - Name of the runnable.
        start_time: datetime
        end_time: datetime | None
        inputs: dict | Any - Run inputs.
        outputs: dict | Any | None - Run outputs.
        error: str | None - Error message if run failed.
        extra: dict - Extra metadata.
        run_type: str - "chain", "llm", "tool", "retriever", etc.
        parent_run_id: UUID | None
        child_runs: list[Run]
        tags: list[str]
        events: list[dict]
        session_id: UUID | None - LangSmith project ID.
        reference_example_id: UUID | None
        serialized: dict | None
    """

class RunLog(BaseModel):
    """Log of run events, as JSON patch operations."""
    ops: list[dict]  # JSON patch operations
    state: dict      # Current accumulated state

class RunLogPatch:
    """A single JSON patch operation for RunLog."""
    ops: list[dict]
```

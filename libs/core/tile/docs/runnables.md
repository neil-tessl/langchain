# LCEL / Runnables

LangChain Expression Language (LCEL) is a declarative way to compose chains of `Runnable` objects. All LangChain components (models, prompts, output parsers, retrievers, tools, etc.) implement the `Runnable` protocol, providing a unified interface for sync/async, batch, and streaming execution.

## Capabilities

### Runnable Protocol

The `Runnable` abstract base class defines the core interface. All concrete implementations inherit from it.

```python { .api }
class Runnable(ABC, Generic[Input, Output]):
    """Abstract base for all composable units."""

    def invoke(self, input: Input, config: RunnableConfig | None = None, **kwargs: Any) -> Output:
        """Transform a single input into a single output (synchronous).

        Args:
            input: The input to transform.
            config: Optional configuration (tags, metadata, callbacks, run_name, etc.)

        Returns:
            The transformed output.
        """

    async def ainvoke(self, input: Input, config: RunnableConfig | None = None, **kwargs: Any) -> Output:
        """Async version of invoke."""

    def batch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Output]:
        """Transform a list of inputs, running concurrently where possible.

        Args:
            inputs: List of inputs to transform.
            config: Single config or list of per-input configs.
            return_exceptions: If True, return exceptions instead of raising them.

        Returns:
            List of outputs corresponding to inputs.
        """

    async def abatch(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> list[Output]:
        """Async version of batch."""

    def batch_as_completed(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> Iterator[tuple[int, Output | Exception]]:
        """Run batch, yielding (index, output) tuples as each completes."""

    async def abatch_as_completed(
        self,
        inputs: list[Input],
        config: RunnableConfig | list[RunnableConfig] | None = None,
        *,
        return_exceptions: bool = False,
        **kwargs: Any,
    ) -> AsyncIterator[tuple[int, Output | Exception]]:
        """Async version of batch_as_completed."""

    def stream(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> Iterator[Output]:
        """Stream output chunks from a single input.

        Yields output chunks as they become available.
        """

    async def astream(
        self, input: Input, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AsyncIterator[Output]:
        """Async version of stream."""

    async def astream_log(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        diff: bool = True,
        with_streamed_output_list: bool = True,
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[RunLogPatch | RunLog]:
        """Stream output and intermediate run logs.

        Yields RunLogPatch (JSON patch ops) if diff=True, or RunLog if diff=False.
        Filter with include/exclude_names/types/tags parameters.
        """

    async def astream_events(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        *,
        version: Literal["v1", "v2"] = "v2",
        include_names: Sequence[str] | None = None,
        include_types: Sequence[str] | None = None,
        include_tags: Sequence[str] | None = None,
        exclude_names: Sequence[str] | None = None,
        exclude_types: Sequence[str] | None = None,
        exclude_tags: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[StreamEvent]:
        """Stream events from the runnable execution.

        StreamEvent has keys: event, name, run_id, parent_ids (v2 only), tags,
        metadata, data. Events follow pattern: on_{type}_{start|stream|end}.
        Custom events (dispatched via dispatch_custom_event) appear as on_custom_event.
        """

    def transform(
        self,
        input: Iterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[Output]:
        """Transform a streaming input, yielding streaming output."""

    async def atransform(
        self,
        input: AsyncIterator[Input],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Output]:
        """Async version of transform."""
```

### Composing Runnables

Runnables can be composed using the `|` pipe operator or explicit classes. Composition methods are available on all Runnables.

```python { .api }
class Runnable:
    def __or__(self, other: Runnable | Callable) -> RunnableSequence: ...
    def __ror__(self, other: Runnable | Callable) -> RunnableSequence: ...

    def pipe(
        self,
        *others: Runnable | Callable,
        name: str | None = None,
    ) -> RunnableSerializable:
        """Chain runnables together sequentially (same as | operator).

        Args:
            *others: Runnables or callables to chain after this one.
            name: Optional name for the resulting chain.
        """

    def pick(self, keys: str | list[str]) -> RunnableSerializable[Any, Any]:
        """Pick specific keys from a dict output.

        Args:
            keys: Key name or list of key names to pick from dict output.
        """

    def assign(self, **kwargs: Runnable | Callable) -> RunnableSerializable:
        """Add new keys to a dict output from other runnables.

        Args:
            **kwargs: Mapping of new key names to runnables/callables that produce values.
        """
```

**Usage examples:**

```python
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough

add_one = RunnableLambda(lambda x: x + 1)
mul_two = RunnableLambda(lambda x: x * 2)

# Sequential: output of first feeds into second
sequence = add_one | mul_two
sequence.invoke(3)  # (3+1)*2 = 8

# Parallel: same input to both, returns dict
parallel = RunnableParallel({"add": add_one, "mul": mul_two})
parallel.invoke(3)  # {"add": 4, "mul": 6}

# Dict literal in sequence creates RunnableParallel
chain = add_one | {"double": mul_two, "original": RunnablePassthrough()}
chain.invoke(3)  # {"double": 8, "original": 4}
```

### RunnableSequence

Chains runnables sequentially. Output of each step feeds into the next.

```python { .api }
class RunnableSequence(RunnableSerializable[Input, Output]):
    """A sequence of runnables where output of each step is input to next.

    Created via | operator or passing list to constructor.
    """
    first: Runnable[Input, Any]
    middle: list[Runnable[Any, Any]]
    last: Runnable[Any, Output]

    @property
    def steps(self) -> list[Runnable[Any, Any]]:
        """All steps in order."""
```

### RunnableParallel / RunnableMap

Runs multiple runnables on the same input in parallel, returns dict of outputs.

```python { .api }
class RunnableParallel(RunnableSerializable[Input, dict[str, Any]]):
    """Runs runnables in parallel, passing same input to each.

    Accepts dict of name -> runnable/callable.
    """

    def __init__(self, **kwargs: Runnable | Callable) -> None: ...
    # or: RunnableParallel({"key1": r1, "key2": r2})
```

```python
from langchain_core.runnables import RunnableParallel, RunnableLambda

chain = RunnableParallel(
    sentiment=RunnableLambda(analyze_sentiment),
    summary=RunnableLambda(summarize),
)
result = chain.invoke("Some text...")
# {"sentiment": ..., "summary": ...}
```

### RunnableLambda

Wraps a Python callable (sync or async) as a Runnable.

```python { .api }
class RunnableLambda(RunnableSerializable[Input, Output]):
    """Wraps a Python function as a Runnable.

    The function may optionally accept a second parameter of type RunnableConfig.
    Generator functions are supported and enable streaming.
    """

    def __init__(
        self,
        func: Callable[[Input], Output] | Callable[[Input], Iterator[Output]],
        afunc: Callable[[Input], Awaitable[Output]] | Callable[[Input], AsyncIterator[Output]] | None = None,
        name: str | None = None,
    ) -> None: ...
```

```python
from langchain_core.runnables import RunnableLambda

# Basic
double = RunnableLambda(lambda x: x * 2)
double.invoke(5)  # 10

# With config
def format_with_config(x: str, config: RunnableConfig) -> str:
    return f"[{config.get('run_name', 'default')}] {x}"

r = RunnableLambda(format_with_config)

# Streaming with generator
def stream_words(text: str) -> Iterator[str]:
    for word in text.split():
        yield word

streamer = RunnableLambda(stream_words)
```

### RunnableBranch

Routes input to different runnables based on conditional checks.

```python { .api }
class RunnableBranch(RunnableSerializable[Input, Output]):
    """Routes to different runnables based on conditions.

    Accepts (condition, runnable) tuples, with the last argument being the default.
    Each condition is a callable or Runnable returning bool.
    First matching branch is used; the last (default) branch runs if none match.

    Requires at least 2 arguments (at least one condition branch + default).
    """

    branches: Sequence[tuple[Runnable[Input, bool], Runnable[Input, Output]]]
    default: Runnable[Input, Output]

    def __init__(
        self,
        *branches: tuple[Runnable[Input, bool] | Callable[[Input], bool], Runnable[Input, Output]] | Runnable[Input, Output] | Callable[[Input], Output],
    ) -> None:
        """Initialize with condition-runnable pairs; last arg is the default.

        Args:
            *branches: (condition, runnable) tuple pairs, followed by a default
                       runnable as the final positional argument.
        """
```

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda

branch = RunnableBranch(
    (lambda x: x > 10, RunnableLambda(lambda x: f"big: {x}")),
    (lambda x: x > 0, RunnableLambda(lambda x: f"small: {x}")),
    RunnableLambda(lambda x: f"non-positive: {x}"),  # default (last arg)
)
branch.invoke(15)   # "big: 15"
branch.invoke(5)    # "small: 5"
branch.invoke(-1)   # "non-positive: -1"
```

### RunnablePassthrough

Passes input through unchanged. Useful in parallel chains to preserve input.

```python { .api }
class RunnablePassthrough(RunnableSerializable[Other, Other]):
    """Passes input through unchanged.

    Also provides assign() to add keys to a dict input.
    """

    @classmethod
    def assign(cls, **kwargs: Runnable | Callable | dict) -> RunnableAssign:
        """Create a RunnableAssign that adds keys to input dict."""
```

```python
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

# Preserve input while also computing something
chain = {
    "original": RunnablePassthrough(),
    "doubled": RunnableLambda(lambda x: x * 2),
}
# RunnableParallel is created automatically from dict literal

# Add keys to dict input
from langchain_core.runnables import RunnableParallel
augment = RunnablePassthrough.assign(doubled=lambda x: x["value"] * 2)
augment.invoke({"value": 5})  # {"value": 5, "doubled": 10}
```

### RunnableAssign

Adds new keys to a dict input from a `RunnableParallel`.

```python { .api }
class RunnableAssign(RunnableSerializable[dict[str, Any], dict[str, Any]]):
    """Adds new keys from a RunnableParallel to input dict."""
    mapper: RunnableParallel[dict[str, Any]]
```

### RunnablePick

Picks a subset of keys from a dict.

```python { .api }
class RunnablePick(RunnableSerializable[dict[str, Any], Any]):
    """Picks one or more keys from a dict input."""
    keys: str | list[str]
```

### RunnableWithFallbacks

Adds fallback runnables to handle failures.

```python { .api }
class RunnableWithFallbacks(RunnableSerializable[Input, Output]):
    """Runnable with fallbacks for error handling.

    Tries the primary runnable, then each fallback in order on exception.
    """
    runnable: Runnable[Input, Output]
    fallbacks: Sequence[Runnable[Input, Output]]
    exceptions_to_handle: tuple[type[BaseException], ...]
    exception_key: str | None  # If set, pass exception to fallback under this key
```

Created via:
```python
chain_with_fallbacks = chain.with_fallbacks([fallback_chain])
```

### RunnableWithMessageHistory

Wraps a runnable to persist chat history between invocations.

```python { .api }
class RunnableWithMessageHistory(RunnableSerializable):
    """Manages chat history for stateful conversational chains.

    Requires a get_session_history callable that returns BaseChatMessageHistory
    given a session_id (and possibly other keys).
    """

    def __init__(
        self,
        runnable: Runnable[LanguageModelInput | dict, str | BaseMessage | dict],
        get_session_history: Callable[..., BaseChatMessageHistory],
        *,
        input_messages_key: str | None = None,
        output_messages_key: str | None = None,
        history_messages_key: str | None = None,
        history_factory_config: list[ConfigurableFieldSpec] | None = None,
    ) -> None: ...
```

```python
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.messages import BaseMessage
from pydantic import BaseModel

class InMemoryHistory(BaseChatMessageHistory, BaseModel):
    messages: list[BaseMessage] = []
    def add_messages(self, messages): self.messages.extend(messages)
    def clear(self): self.messages = []

store = {}
def get_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:
        store[session_id] = InMemoryHistory()
    return store[session_id]

chain_with_history = RunnableWithMessageHistory(
    chain,  # chain that uses {history} and {question}
    get_history,
    input_messages_key="question",
    history_messages_key="history",
)
result = chain_with_history.invoke(
    {"question": "Hello!"},
    config={"configurable": {"session_id": "user123"}},
)
```

### RunnableGenerator

Wraps a generator function as a streaming Runnable.

```python { .api }
class RunnableGenerator(Runnable[Input, Output]):
    """Wraps a generator or async generator function as a Runnable.

    The function takes an Iterator[Input] or AsyncIterator[Input] as input
    and yields Output chunks.
    """

    def __init__(
        self,
        transform: Callable[[Iterator[Input]], Iterator[Output]] | Callable[[AsyncIterator[Input]], AsyncIterator[Output]],
        atransform: Callable[[AsyncIterator[Input]], AsyncIterator[Output]] | None = None,
    ) -> None: ...
```

### RunnableBinding

A `Runnable` that wraps another `Runnable` with bound kwargs or config. Created via `Runnable.bind()`, `Runnable.with_config()`, `Runnable.with_retry()`, etc.

```python { .api }
class RunnableBinding(RunnableSerializable[Input, Output]):
    """Wraps a Runnable with additional kwargs or config.

    A RunnableBinding is a "runnable decorator" that preserves batching,
    streaming, and async support while adding bound kwargs/config.

    Fields:
        bound: Runnable[Input, Output] - The wrapped runnable.
        kwargs: dict[str, Any] - Kwargs to pass on each invocation.
        config: RunnableConfig - Config to merge on each invocation.
        config_factories: list[Callable[[RunnableConfig], RunnableConfig]] - Factories for config.
        custom_input_type: type | None - Override for input type.
        custom_output_type: type | None - Override for output type.
    """

    bound: Runnable[Input, Output]
    kwargs: dict[str, Any]
    config: RunnableConfig

    def bind(self, **kwargs: Any) -> Runnable[Input, Output]:
        """Return a new RunnableBinding with additional bound kwargs."""

    def with_config(
        self,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Runnable[Input, Output]:
        """Return a new RunnableBinding with merged config."""
```

```python
from langchain_core.runnables import RunnableBinding

# Typically created via runnable methods (not direct instantiation):
model_with_stop = model.bind(stop=["\n"])  # Returns RunnableBinding
configured = chain.with_config(run_name="my-chain")  # Returns RunnableBinding
```

### RouterRunnable

Routes inputs to different runnables based on a key.

```python { .api }
class RouterRunnable(RunnableSerializable[RouterInput, Output]):
    """Routes to different runnables based on input key."""
    runnables: dict[str, Runnable[Any, Output]]

class RouterInput(TypedDict):
    key: str
    input: Any
```

### Configuration

The `RunnableConfig` TypedDict controls execution behavior. Can be passed to any method.

```python { .api }
class RunnableConfig(TypedDict, total=False):
    tags: list[str]
    """Tags for this call and sub-calls (for filtering/tracing)."""

    metadata: dict[str, Any]
    """Metadata for this call and sub-calls (JSON-serializable)."""

    callbacks: Callbacks
    """Callback handlers for this call."""

    run_name: str
    """Name for the tracer run (defaults to class name)."""

    max_concurrency: int | None
    """Max parallel calls in batch operations."""

    recursion_limit: int
    """Max recursion depth (default: 25)."""

    configurable: dict[str, Any]
    """Runtime values for configurable fields declared via configurable_fields()."""

    run_id: uuid.UUID | None
    """Custom run ID for tracing."""
```

```python
result = chain.invoke(
    input,
    config={
        "tags": ["production"],
        "metadata": {"user_id": "abc"},
        "run_name": "my-chain",
        "configurable": {"model": "gpt-4"},
    }
)
```

### Configuration Functions

```python { .api }
def ensure_config(config: RunnableConfig | None = None) -> RunnableConfig:
    """Return a complete config with defaults filled in."""

def get_config_list(
    config: RunnableConfig | list[RunnableConfig] | None,
    length: int,
) -> list[RunnableConfig]:
    """Expand a single config or list of configs to length `length`."""

def patch_config(
    config: RunnableConfig | None,
    *,
    callbacks: Callbacks = None,
    recursion_limit: int | None = None,
    max_concurrency: int | None = None,
    run_name: str | None = None,
    configurable: dict[str, Any] | None = None,
) -> RunnableConfig:
    """Create a modified copy of a config."""

async def run_in_executor(
    executor: Executor | None,
    func: Callable[..., T],
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run a synchronous function in a thread pool executor."""
```

### Modifying Runnable Behavior

Methods available on all Runnables:

```python { .api }
class Runnable:
    def bind(self, **kwargs: Any) -> Runnable[Input, Output]:
        """Bind default kwargs to be passed at invocation time.

        Args:
            **kwargs: Keyword arguments to bind (e.g., stop=["\\n"]).
        """

    def with_config(
        self,
        config: RunnableConfig | None = None,
        *,
        run_name: str | None = None,
        metadata: dict[str, Any] | None = None,
        max_concurrency: int | None = None,
        recursion_limit: int | None = None,
        configurable: dict[str, Any] | None = None,
    ) -> Runnable[Input, Output]:
        """Bind a RunnableConfig to this Runnable."""

    def with_retry(
        self,
        *,
        retry_if_exception_type: tuple[type[BaseException], ...] = (Exception,),
        wait_exponential_jitter: bool = True,
        stop_after_attempt: int = 3,
    ) -> Runnable[Input, Output]:
        """Add automatic retry with exponential backoff."""

    def with_fallbacks(
        self,
        fallbacks: Sequence[Runnable[Input, Output]],
        *,
        exceptions_to_handle: tuple[type[BaseException], ...] = (Exception,),
        exception_key: str | None = None,
    ) -> RunnableWithFallbacks[Input, Output]:
        """Add fallback runnables for error handling."""

    def with_listeners(
        self,
        *,
        on_start: Callable[[Run], None] | None = None,
        on_end: Callable[[Run], None] | None = None,
        on_error: Callable[[Run], None] | None = None,
    ) -> Runnable[Input, Output]:
        """Add lifecycle listeners (sync callbacks on Run objects)."""

    async def with_alisteners(
        self,
        *,
        on_start: AsyncListener | None = None,
        on_end: AsyncListener | None = None,
        on_error: AsyncListener | None = None,
    ) -> Runnable[Input, Output]:
        """Add async lifecycle listeners."""

    def with_types(
        self,
        *,
        input_type: type[Input] | None = None,
        output_type: type[Output] | None = None,
    ) -> Runnable[Input, Output]:
        """Override input/output type annotations."""

    def map(self) -> Runnable[list[Input], list[Output]]:
        """Return a Runnable that maps over a list of inputs."""

    def as_tool(
        self,
        name: str | None = None,
        description: str | None = None,
        arg_types: dict[str, type] | None = None,
    ) -> BaseTool:
        """Convert this Runnable to a BaseTool."""

    def get_name(self, suffix: str | None = None, *, name: str | None = None) -> str:
        """Get the name of the Runnable."""

    @property
    def input_schema(self) -> type[BaseModel]:
        """Pydantic schema for the input type."""

    @property
    def output_schema(self) -> type[BaseModel]:
        """Pydantic schema for the output type."""

    def config_schema(self, *, include: Sequence[str] | None = None) -> type[BaseModel]:
        """Pydantic schema for the config."""

    def get_graph(self, config: RunnableConfig | None = None) -> Graph:
        """Get the graph representation of this runnable."""

    def get_prompts(self, config: RunnableConfig | None = None) -> list[BasePromptTemplate]:
        """Get all prompt templates in this runnable."""
```

### Configurable Runnables

Make fields of a Runnable configurable at runtime.

```python { .api }
class RunnableSerializable(Serializable, Runnable[Input, Output]):
    def configurable_fields(
        self,
        **kwargs: ConfigurableField | ConfigurableFieldSingleOption | ConfigurableFieldMultiOption,
    ) -> RunnableSerializable:
        """Mark fields as configurable via RunnableConfig.configurable.

        Args:
            **kwargs: Field names mapped to ConfigurableField specifications.
        """

    def configurable_alternatives(
        self,
        which: ConfigurableField,
        *,
        default_key: str = "default",
        prefix_keys: bool = False,
        **kwargs: Runnable[Input, Output] | Callable[[], Runnable[Input, Output]],
    ) -> RunnableSerializable:
        """Allow runtime selection of alternative Runnable implementations."""

class ConfigurableField(NamedTuple):
    id: str
    name: str | None = None
    description: str | None = None
    annotation: Any = None
    is_shared: bool = False

class ConfigurableFieldSingleOption(NamedTuple):
    id: str
    options: dict[str, Any]
    default: Any
    name: str | None = None
    description: str | None = None
    is_shared: bool = False

class ConfigurableFieldMultiOption(NamedTuple):
    id: str
    options: dict[str, Any]
    default: list[str]
    name: str | None = None
    description: str | None = None
    is_shared: bool = False

class ConfigurableFieldSpec(NamedTuple):
    id: str
    annotation: Any
    name: str | None = None
    description: str | None = None
    default: Any = None
    is_shared: bool = False
    dependencies: list[str] | None = None
```

```python
from langchain_core.runnables import ConfigurableField

# Make a model's temperature configurable
configurable_model = model.configurable_fields(
    temperature=ConfigurableField(
        id="temperature",
        name="Temperature",
        description="The sampling temperature",
    )
)
result = configurable_model.invoke(
    "Hello!",
    config={"configurable": {"temperature": 0.9}},
)
```

### `chain` Decorator

```python { .api }
def chain(func: Callable[[Input], Iterator[Output] | AsyncIterator[Output]]) -> RunnableGenerator:
    """Decorator that wraps a generator function as a RunnableGenerator.

    The decorated function becomes a Runnable supporting streaming.
    """
```

```python
from langchain_core.runnables import chain

@chain
def custom_chain(input: dict) -> Iterator[str]:
    prompt_val = prompt.invoke(input)
    for chunk in model.stream(prompt_val):
        yield chunk.content
```

### Utility Functions and Classes

```python { .api }
def add(addables: Iterable[Addable]) -> Addable | None:
    """Add a sequence of addable values (e.g., message chunks during streaming).

    Supports any type implementing __add__.
    """

async def aadd(addables: AsyncIterable[Addable]) -> Addable | None:
    """Async version of add."""

class AddableDict(dict[str, Any]):
    """A dict subclass whose values support addition.

    Used to merge streaming outputs from RunnableParallel.
    """

    def __add__(self, other: AddableDict) -> AddableDict: ...
    def __radd__(self, other: AddableDict) -> AddableDict: ...
```

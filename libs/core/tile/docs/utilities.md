# Serialization, Globals & Utilities

Core serialization framework, global settings, agent schemas, structured query types, and general utility functions.

## Capabilities

### Serialization

All major LangChain objects extend `Serializable` for JSON serialization/deserialization.

```python { .api }
class Serializable(BaseModel, ABC):
    """Base class for objects that can be serialized to/from JSON.

    Subclasses should:
    1. Return True from is_lc_serializable() if they support serialization.
    2. Return their namespace from get_lc_namespace() (e.g., ["langchain", "prompts", "chat"]).
    3. Optionally declare lc_secrets for secret fields.
    4. Optionally declare lc_attributes for non-pydantic fields to include.
    """

    @classmethod
    def is_lc_serializable(cls) -> bool:
        """Return True if this class supports LangChain serialization."""
        return False  # Default: not serializable

    @classmethod
    def get_lc_namespace(cls) -> list[str]:
        """Return the namespace for this class (e.g., ["langchain", "prompts"]).

        Used during deserialization to locate the class.
        """
        return []

    @property
    def lc_secrets(self) -> dict[str, str]:
        """Map of field names to their secret env var names.

        Fields listed here will be hidden during serialization.
        Example: {"api_key": "OPENAI_API_KEY"}
        """
        return {}

    @property
    def lc_attributes(self) -> dict[str, Any]:
        """Extra non-pydantic attributes to include in serialization."""
        return {}

    @property
    def lc_id(self) -> list[str]:
        """Full class ID: namespace + class name."""

    def to_json(self) -> SerializedConstructor | SerializedNotImplemented:
        """Serialize to a JSON-compatible dict."""

    def to_json_not_implemented(self) -> SerializedNotImplemented:
        """Return a 'not implemented' serialization marker."""


class SerializedConstructor(TypedDict):
    """Serialized representation of a Serializable object."""
    lc: int           # Version (always 1)
    type: Literal["constructor"]
    id: list[str]     # Namespace + class name
    kwargs: dict      # Constructor kwargs

class SerializedSecret(TypedDict):
    """Serialized representation of a secret value."""
    lc: int
    type: Literal["secret"]
    id: list[str]

class SerializedNotImplemented(TypedDict):
    """Placeholder for non-serializable objects."""
    lc: int
    type: Literal["not_implemented"]
    id: list[str]
    repr: str | None

class InitValidator:
    """Mixin providing __init__ validation for Serializable objects."""
```

```python { .api }
def dumps(obj: Serializable, *, pretty: bool = False) -> str:
    """Serialize a LangChain Serializable object to JSON string.

    Args:
        obj: The object to serialize (must be Serializable).
        pretty: If True, indent JSON with 2 spaces.

    Returns:
        JSON string representation.
    """

def dumpd(obj: Serializable) -> dict:
    """Serialize a LangChain Serializable object to a dict.

    Args:
        obj: The object to serialize.

    Returns:
        Dict representation suitable for JSON encoding.
    """

def load(
    text: str | dict,
    *,
    secrets_map: dict[str, str] | None = None,
    valid_namespaces: list[str] | None = None,
    secrets_from_env: bool = True,
    additional_import_mappings: dict[tuple[str, ...], tuple[str, ...]] | None = None,
) -> Any:
    """Deserialize a JSON string or dict to a LangChain object.

    Args:
        text: JSON string or dict from dumps/dumpd.
        secrets_map: Map of env var names to secret values.
        valid_namespaces: Additional module namespaces to allow.
        secrets_from_env: Load secrets from environment variables.
        additional_import_mappings: Override import paths for migration.

    Returns:
        Deserialized LangChain object.
    """

def loads(
    text: str,
    *,
    secrets_map: dict[str, str] | None = None,
    valid_namespaces: list[str] | None = None,
    secrets_from_env: bool = True,
    additional_import_mappings: dict[tuple[str, ...], tuple[str, ...]] | None = None,
) -> Any:
    """Same as load() but always takes a string."""
```

```python
from langchain_core.load import dumps, loads, dumpd, load

# Serialize
json_str = dumps(prompt_template)
d = dumpd(prompt_template)

# Deserialize
restored = loads(json_str)
restored2 = load(d)
```

### Global Settings

```python { .api }
def set_verbose(value: bool) -> None:
    """Enable/disable verbose logging globally.

    When True, all chains and LLMs print inputs/outputs.
    """

def get_verbose() -> bool:
    """Get the current verbose setting."""

def set_debug(value: bool) -> None:
    """Enable/disable debug mode globally.

    When True, all chains and LLMs print detailed debug information.
    """

def get_debug() -> bool:
    """Get the current debug setting."""

def set_llm_cache(value: BaseCache | None) -> None:
    """Set the global LLM response cache.

    All LLM calls will use this cache if set. Pass None to disable caching.
    """

def get_llm_cache() -> BaseCache | None:
    """Get the current global LLM cache, or None if not set."""
```

### Agent Schemas

Legacy agent action/finish types for compatibility with existing agent implementations.

```python { .api }
class AgentAction(Serializable):
    """Represents a tool invocation request from an agent.

    Fields:
        tool: str - Name of the tool to invoke.
        tool_input: str | dict - Input to the tool.
        log: str - LLM reasoning/prediction log.
        type: Literal["AgentAction"] = "AgentAction"
    """

    tool: str
    tool_input: str | dict
    log: str
    type: Literal["AgentAction"] = "AgentAction"

    def __init__(self, tool: str, tool_input: str | dict, log: str, **kwargs) -> None: ...

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert to messages for conversation reconstruction."""


class AgentActionMessageLog(AgentAction):
    """AgentAction with full message log for chat model agents.

    Fields:
        message_log: Sequence[BaseMessage] - Full LLM prediction as messages.
        type: Literal["AgentActionMessageLog"]
    """

    message_log: Sequence[BaseMessage]
    type: Literal["AgentActionMessageLog"] = "AgentActionMessageLog"  # type: ignore


class AgentFinish(Serializable):
    """Final return value from an agent.

    Fields:
        return_values: dict - Return value dict (usually {"output": ...}).
        log: str - LLM reasoning log.
        type: Literal["AgentFinish"] = "AgentFinish"
    """

    return_values: dict
    log: str
    type: Literal["AgentFinish"] = "AgentFinish"

    def __init__(self, return_values: dict, log: str, **kwargs) -> None: ...

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert finish to messages (returns [AIMessage(content=log)])."""


class AgentStep(Serializable):
    """Result of an agent action (action + observation pair).

    Fields:
        action: AgentAction - The action that was taken.
        observation: Any - The result/observation from the action.
    """

    action: AgentAction
    observation: Any

    @property
    def messages(self) -> Sequence[BaseMessage]:
        """Convert to messages for conversation reconstruction."""
```

### Outputs

Classes representing LLM generation results.

```python { .api }
class Generation(Serializable):
    """A single LLM text generation.

    Fields:
        text: str - Generated text.
        generation_info: dict | None - Extra metadata from provider.
        type: str = "Generation"
    """
    text: str
    generation_info: dict | None = None

class GenerationChunk(Generation):
    """Streaming chunk of a Generation. Supports + operator."""

class ChatGeneration(Generation):
    """A single chat model generation.

    Fields:
        text: str - Text content (same as message.content if string).
        message: BaseMessage - The actual message object.
        generation_info: dict | None
    """
    text: str = ""
    message: BaseMessage
    generation_info: dict | None = None

class ChatGenerationChunk(ChatGeneration, GenerationChunk):
    """Streaming chunk of a ChatGeneration. Supports + operator."""

class ChatResult:
    """Result from a chat model call.

    Fields:
        generations: list[ChatGeneration]
        llm_output: dict | None - Extra provider metadata.
    """
    generations: list[ChatGeneration]
    llm_output: dict | None = None

class LLMResult:
    """Full result from an LLM call (may include multiple prompts).

    Fields:
        generations: list[list[Generation]] - One list per prompt input.
        llm_output: dict | None - Provider metadata (token counts, etc.).
        run: list[RunInfo] | None - Run IDs for each generation.
        type: str = "LLMResult"
    """
    generations: list[list[Generation]]
    llm_output: dict | None = None
    run: list[RunInfo] | None = None

    def flatten(self) -> list[LLMResult]:
        """Flatten to a list of single-prompt LLMResults."""


class RunInfo(TypedDict):
    """Run metadata."""
    run_id: UUID
```

### Structured Query

Internal representation for structured database/vector store queries.

```python { .api }
class Visitor(ABC):
    """Translates structured queries via visitor pattern.

    Override visit_operation, visit_comparison, visit_structured_query.
    Fields:
        allowed_comparators: Sequence[Comparator] | None
        allowed_operators: Sequence[Operator] | None
    """

    def visit_operation(self, operation: Operation) -> Any:
        """Translate an Operation."""

    def visit_comparison(self, comparison: Comparison) -> Any:
        """Translate a Comparison."""

    def visit_structured_query(self, structured_query: StructuredQuery) -> Any:
        """Translate a StructuredQuery."""


class Operator(str, Enum):
    """Logical operators for structured queries."""
    AND = "and"
    OR = "or"
    NOT = "not"


class Comparator(str, Enum):
    """Comparison operators for structured queries."""
    EQ = "eq"
    NE = "ne"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    CONTAIN = "contain"
    LIKE = "like"
    IN = "in"
    NIN = "nin"


class Expr(BaseModel):
    """Base class for query expressions."""


class FilterDirective(Expr, ABC):
    """Base for filter expressions."""


class Comparison(FilterDirective):
    """A field comparison filter.

    Fields:
        comparator: Comparator - The comparison operator.
        attribute: str - Field name to compare.
        value: Any - Value to compare against.
    """
    comparator: Comparator
    attribute: str
    value: Any


class Operation(FilterDirective):
    """A logical operation combining filter directives.

    Fields:
        operator: Operator - AND, OR, or NOT.
        arguments: list[FilterDirective] - Sub-expressions.
    """
    operator: Operator
    arguments: list[FilterDirective]


class StructuredQuery(Expr):
    """A complete structured query for vector stores.

    Fields:
        query: str - Natural language query string.
        filter: FilterDirective | None - Filter expression.
        limit: int | None - Maximum results to return.
    """
    query: str
    filter: FilterDirective | None = None
    limit: int | None = None
```

### API Management (Beta/Deprecated Decorators)

```python { .api }
def deprecated(
    since: str,
    *,
    removal: str | None = None,
    message: str = "",
    name: str = "",
    alternative: str = "",
    alternative_import: str = "",
    pending: bool = False,
    obj_type: str = "",
    addendum: str = "",
) -> Callable:
    """Decorator marking a class or function as deprecated.

    Emits LangChainDeprecationWarning on use.

    Args:
        since: Version when deprecated (e.g., "0.2.0").
        removal: Version when will be removed.
        message: Custom deprecation message.
        alternative: Replacement class/function name.
        alternative_import: Import path for the alternative.
    """

def beta(
    *,
    since: str | None = None,
    message: str = "",
) -> Callable:
    """Decorator marking a class or function as beta.

    Emits LangChainBetaWarning on use.
    """

def warn_deprecated(
    since: str,
    *,
    removal: str | None = None,
    name: str = "",
    message: str = "",
    alternative: str = "",
    alternative_import: str = "",
    pending: bool = False,
) -> None:
    """Issue a deprecation warning directly (without decorator)."""

def suppress_langchain_deprecation_warning() -> contextmanager:
    """Context manager to suppress LangChainDeprecationWarning."""

def suppress_langchain_beta_warning() -> contextmanager:
    """Context manager to suppress LangChainBetaWarning."""

def surface_langchain_deprecation_warnings() -> None:
    """Enable LangChainDeprecationWarning (called on package import)."""

def surface_langchain_beta_warnings() -> None:
    """Enable LangChainBetaWarning (called on package import)."""

class LangChainDeprecationWarning(DeprecationWarning):
    """Warning class for deprecated LangChain APIs."""

class LangChainBetaWarning(Warning):
    """Warning class for beta LangChain APIs."""
```

### Utility Functions

```python { .api }
def from_env(key: str, /, *, default: str | None = None) -> Callable[[], str | None]:
    """Factory that returns a callable reading an environment variable.

    Used as a Pydantic default_factory.

    Args:
        key: Environment variable name.
        default: Default value if env var not set.

    Returns:
        Callable that returns the env var value.
    """

def secret_from_env(key: str, /, *, default: str | None = None) -> Callable[[], SecretStr | None]:
    """Like from_env but returns a SecretStr factory."""

def get_from_env(key: str, env_key: str, default: str | None = None) -> str:
    """Get value from a string field or environment variable.

    Tries the field value first, falls back to env_key from environment.
    """

def get_from_dict_or_env(
    data: dict[str, Any],
    key: str | list[str],
    env_key: str,
    default: str | None = None,
) -> str:
    """Get a value from a dict or environment variable.

    Args:
        data: Dict to search first.
        key: Key (or list of aliases) to look for in data.
        env_key: Environment variable to fall back to.
        default: Default if not found anywhere.
    """

def convert_to_secret_str(value: str | SecretStr) -> SecretStr:
    """Convert a string to pydantic SecretStr."""

def build_extra_kwargs(
    extra_kwargs: dict[str, Any],
    values: dict[str, Any],
    all_required_field_names: set[str],
) -> dict[str, Any]:
    """Build extra_kwargs dict for Pydantic models with extra fields."""

def check_package_version(
    package: str,
    lt_version: str | None = None,
    lte_version: str | None = None,
    gt_version: str | None = None,
    gte_version: str | None = None,
) -> None:
    """Check that a package is installed and meets version constraints.

    Raises ImportError if the constraint is not satisfied.
    """

def guard_import(
    module_name: str,
    *,
    pip_name: str | None = None,
) -> Any:
    """Import a module, raising a clear error if not installed.

    Args:
        module_name: Module to import.
        pip_name: Package name for pip install message (defaults to module_name).

    Raises:
        ImportError: With installation instructions if module not found.
    """

def get_pydantic_field_names(pydantic_cls: type[BaseModel]) -> set[str]:
    """Get all field names of a Pydantic model class."""

def xor_args(*arg_groups: tuple[str, ...]) -> Callable:
    """Decorator ensuring exactly one arg group is specified.

    Args:
        *arg_groups: Tuples of mutually exclusive argument names.

    Raises:
        ValueError: If zero or multiple groups are specified.
    """

def raise_for_status_with_text(response: Any) -> None:
    """Like response.raise_for_status() but includes response body in error."""

def mock_now(dt_value: datetime) -> contextmanager:
    """Context manager that patches datetime.now() to return dt_value."""

def pre_init(func: Callable) -> Callable:
    """Pydantic v1/v2 compatible decorator for pre-initialization validation.

    Decorate a classmethod with @pre_init to run it before __init__.
    """

def batch_iterate(size: int, iterable: Iterable[T]) -> Iterator[list[T]]:
    """Yield successive chunks of size `size` from iterable.

    Args:
        size: Batch size.
        iterable: Items to batch.

    Yields:
        Lists of at most `size` items.
    """

async def abatch_iterate(size: int, iterable: AsyncIterable[T]) -> AsyncIterator[list[T]]:
    """Async version of batch_iterate."""

def comma_list(lst: list[Any]) -> str:
    """Format a list as 'item1, item2, item3'."""

def stringify_dict(data: dict) -> str:
    """Format a dict as 'key: value\nkey: value\n...'"""

def stringify_value(val: Any) -> str:
    """Convert a value to a human-readable string."""

def sanitize_for_postgres(text: str) -> str:
    """Remove characters that are problematic in Postgres text fields."""

formatter: StringFormatter
"""Pre-initialized string formatter using str.format()."""

class StrictFormatter:
    """String formatter that raises on extra keyword arguments."""

    def format(self, template: str, /, **kwargs: Any) -> str:
        """Format template, raising ValueError if extra kwargs are provided."""

def get_bolded_text(text: str) -> str:
    """Return text formatted with ANSI bold escape codes."""

def get_colored_text(text: str, color: str) -> str:
    """Return text formatted with ANSI color escape codes.

    Args:
        color: Color name ("red", "green", "blue", "yellow", "cyan", "magenta", "white").
    """

def get_color_mapping(
    items: list[str],
    excluded_colors: list[str] | None = None,
) -> dict[str, str]:
    """Assign distinct colors to a list of items.

    Returns:
        Dict mapping item to color name.
    """

def print_text(
    text: str,
    color: str | None = None,
    end: str = "\n",
    file: Any = None,
) -> None:
    """Print text, optionally with ANSI color."""
```

### Environment Info

```python { .api }
def get_runtime_environment() -> dict:
    """Return runtime environment information.

    Returns:
        dict with keys:
            "library_version": str - langchain-core version
            "library": str - "langchain-core"
            "platform": str - OS platform string
            "runtime": str - "python"
            "runtime_version": str - Python version
    """

def print_sys_info(additional_pkgs: Sequence[str] | None = None) -> None:
    """Print system information and LangChain package versions to stdout.

    Useful for debugging and bug reports.

    Args:
        additional_pkgs: Extra package names to include in the output.
    """

VERSION: str  # Current langchain-core version string, e.g., "1.2.19"
```

### Exceptions

```python { .api }
class LangChainException(Exception):
    """Base exception for all LangChain errors."""

class TracerException(LangChainException):
    """Exception raised in tracer code."""

class OutputParserException(ValueError, LangChainException):
    """Raised when output parsing fails.

    Fields:
        observation: str | None - Explanation to send back to LLM.
        llm_output: str | None - The raw LLM output that failed to parse.
        send_to_llm: bool - Whether to send observation and llm_output to LLM.
    """

    def __init__(
        self,
        error: Any,
        observation: str | None = None,
        llm_output: str | None = None,
        send_to_llm: bool = False,
    ) -> None: ...

class ContextOverflowError(LangChainException):
    """Raised when input exceeds the model's context window."""

class ErrorCode(Enum):
    """Standard error codes for LangChain errors."""
    INVALID_PROMPT_INPUT = "INVALID_PROMPT_INPUT"
    INVALID_TOOL_RESULTS = "INVALID_TOOL_RESULTS"
    MESSAGE_COERCION_FAILURE = "MESSAGE_COERCION_FAILURE"
    MODEL_AUTHENTICATION = "MODEL_AUTHENTICATION"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MODEL_RATE_LIMIT = "MODEL_RATE_LIMIT"
    OUTPUT_PARSING_FAILURE = "OUTPUT_PARSING_FAILURE"

def create_message(*, message: str, error_code: ErrorCode) -> str:
    """Create a standardized error message with a troubleshooting link."""
```

### Prompt Values

```python { .api }
class PromptValue(Serializable, ABC):
    """Abstract base for prompt inputs accepted by language models."""

    def to_string(self) -> str:
        """Convert to a plain string (for use with LLMs)."""

    def to_messages(self) -> list[BaseMessage]:
        """Convert to a list of messages (for chat models)."""

class StringPromptValue(PromptValue):
    """String-based prompt value."""
    text: str

class ChatPromptValue(PromptValue):
    """Chat-based prompt value (list of messages)."""
    messages: Sequence[BaseMessage]

class ChatPromptValueConcrete(ChatPromptValue):
    """Concrete chat prompt value (messages stored as list, not sequence)."""
    messages: list[BaseMessage]
```

### Chat Sessions and Loaders

```python { .api }
class ChatSession(TypedDict):
    """A single chat session with a list of messages."""
    messages: list[BaseMessage]

class BaseChatLoader(ABC):
    """Abstract base for loading chat sessions from external sources."""

    def lazy_load(self) -> Iterator[ChatSession]:
        """Lazily load chat sessions from the source."""
```

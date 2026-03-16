# Tools

Tools are functions that LLM agents can invoke. They implement the `Runnable` protocol and can be called with a string input (for legacy tools) or dict input (for structured tools) or `ToolCall` dict.

## Capabilities

### BaseTool

The abstract base class for all tools.

```python { .api }
class BaseTool(RunnableSerializable[str | dict | ToolCall, Any]):
    """Abstract base for all LangChain tools.

    Fields:
        name: str - Tool name (used by LLM to invoke).
        description: str - Human-readable description (used by LLM to choose tool).
        args_schema: type[BaseModel] | None - Pydantic schema for arguments.
        return_direct: bool = False - If True, return tool output directly to user.
        verbose: bool = False - Log tool invocations.
        callbacks: Callbacks = None - Callbacks for this tool.
        callback_manager: CallbackManager | None - Deprecated, use callbacks.
        tags: list[str] | None - Tags for tracing.
        metadata: dict | None - Metadata for tracing.
        handle_tool_error: bool | str | Callable[[ToolException], str] | None = False
            - How to handle ToolException:
              False: re-raise the exception
              True: return str(exception)
              str: return this string
              Callable: call with exception, return result
        handle_validation_error: bool | str | Callable[[ValidationError], str] | None = False
            - How to handle Pydantic ValidationError (same behavior as handle_tool_error).
        response_format: Literal["content", "content_and_artifact"] = "content"
            - "content": tool returns content directly.
            - "content_and_artifact": tool returns (content, artifact) tuple.
    """

    name: str
    description: str
    args_schema: type[BaseModel] | None = None
    return_direct: bool = False
    verbose: bool = False
    callbacks: Callbacks = None
    tags: list[str] | None = None
    metadata: dict | None = None
    handle_tool_error: bool | str | Callable | None = False
    handle_validation_error: bool | str | Callable | None = False
    response_format: Literal["content", "content_and_artifact"] = "content"

    def invoke(
        self,
        input: str | dict | ToolCall,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        """Invoke the tool (calls run internally)."""

    async def ainvoke(self, input: str | dict | ToolCall, ...) -> Any:
        """Async invoke."""

    def run(
        self,
        tool_input: str | dict,
        verbose: bool | None = None,
        start_color: str | None = "green",
        end_color: str | None = "green",
        callbacks: Callbacks = None,
        *,
        tags: list[str] | None = None,
        metadata: dict | None = None,
        run_name: str | None = None,
        run_id: uuid.UUID | None = None,
        config: RunnableConfig | None = None,
        tool_call_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Run the tool with the given input.

        Handles error handling (handle_tool_error, handle_validation_error).
        Returns content, or ToolMessage if response_format="content_and_artifact".
        """

    async def arun(self, tool_input: str | dict, ...) -> Any:
        """Async version of run."""

    @property
    def args(self) -> dict:
        """Return the args schema as a JSON-compatible dict."""

    @property
    def tool_call_schema(self) -> type[BaseModel]:
        """Return the schema for tool calls (including injected args)."""

    @property
    def is_single_input(self) -> bool:
        """Return True if the tool accepts a single string input."""

    def get_input_schema(self, config: RunnableConfig | None = None) -> type[BaseModel]:
        """Return the input schema (args_schema or auto-generated)."""

    # Abstract method to implement:
    def _run(self, *args: Any, **kwargs: Any) -> Any:
        """Implement the core tool logic here."""

    async def _arun(self, *args: Any, **kwargs: Any) -> Any:
        """Implement async tool logic (defaults to running _run in executor)."""
```

### StructuredTool

Tool with typed arguments using Pydantic.

```python { .api }
class StructuredTool(BaseTool):
    """Tool built from a function with typed arguments.

    Fields:
        func: Callable - Sync function implementing the tool logic.
        coroutine: Callable | None - Async version of func.
    """

    func: Callable[..., Any] | None = None
    coroutine: Callable[..., Awaitable[Any]] | None = None

    @classmethod
    def from_function(
        cls,
        func: Callable | None = None,
        name: str | None = None,
        description: str | None = None,
        return_direct: bool = False,
        args_schema: type[BaseModel] | None = None,
        coroutine: Callable[..., Awaitable[Any]] | None = None,
        *,
        parse_docstring: bool = False,
        error_on_invalid_docstring: bool = False,
        infer_schema: bool = True,
        response_format: Literal["content", "content_and_artifact"] = "content",
        **kwargs: Any,
    ) -> StructuredTool:
        """Create a StructuredTool from a function.

        Args:
            func: The function to wrap.
            name: Tool name (defaults to func.__name__).
            description: Tool description (defaults to func docstring).
            return_direct: Return output directly to user.
            args_schema: Explicit Pydantic schema (auto-inferred if None).
            coroutine: Async version of func.
            parse_docstring: Parse docstring for arg descriptions.
            infer_schema: Auto-generate schema from type annotations.
            response_format: "content" or "content_and_artifact".
        """
```

### Simple Tool

```python { .api }
class Tool(BaseTool):
    """Simple tool with a single string input.

    Fields:
        func: Callable[[str], str] | None - Sync function.
        coroutine: Callable[[str], Awaitable[str]] | None - Async function.
    """

    func: Callable[[str], str] | None = None
    coroutine: Callable[[str], Awaitable[str]] | None = None
```

### @tool Decorator

```python { .api }
def tool(
    *args: str | Callable | Runnable,
    return_direct: bool = False,
    args_schema: type[BaseModel] | None = None,
    infer_schema: bool = True,
    response_format: Literal["content", "content_and_artifact"] = "content",
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = False,
) -> Callable | StructuredTool:
    """Decorator to create a StructuredTool from a function.

    Can be used as @tool or @tool(name, description).
    The function's docstring is used as the description.
    Type annotations are used to build the args schema.

    For response_format="content_and_artifact", function must return
    a (content, artifact) tuple.
    """
```

```python
from langchain_core.tools import tool
from pydantic import BaseModel, Field

# Simple usage - name and description from function
@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather for a city.

    Args:
        city: The city to get weather for.
        unit: Temperature unit, either 'celsius' or 'fahrenheit'.
    """
    return f"The weather in {city} is 22°{unit[0].upper()}"

# With explicit metadata
@tool("web_search", return_direct=True)
def search(query: str) -> str:
    """Search the web for information."""
    return search_api(query)

# Async tool
@tool
async def fetch_data(url: str) -> dict:
    """Fetch data from a URL."""
    async with aiohttp.ClientSession() as session:
        async with session.get(url) as resp:
            return await resp.json()

# content_and_artifact format
@tool(response_format="content_and_artifact")
def process_file(path: str) -> tuple[str, bytes]:
    """Process a file and return a summary and the file bytes."""
    content = Path(path).read_bytes()
    return f"Processed {len(content)} bytes", content
```

### BaseToolkit

```python { .api }
class BaseToolkit(ABC):
    """Abstract base for a collection of related tools.

    Implement get_tools() to return the list of tools.
    """

    def get_tools(self) -> list[BaseTool]:
        """Return the list of tools in this toolkit."""
```

### Injected Arguments

Annotate tool parameters that should be injected at runtime, not provided by the LLM.

```python { .api }
class InjectedToolArg:
    """Annotation for tool arguments injected at runtime (hidden from schema).

    Use as a type annotation: `arg: Annotated[type, InjectedToolArg()]`
    """


class InjectedToolCallId(InjectedToolArg):
    """Annotation to inject the tool_call_id from the ToolCall.

    The annotated parameter will receive the tool call ID automatically.
    """
```

```python
from typing import Annotated
from langchain_core.tools import tool, InjectedToolArg, InjectedToolCallId

@tool
def my_tool(
    query: str,
    session: Annotated[Session, InjectedToolArg()],  # Not in schema
    tool_call_id: Annotated[str, InjectedToolCallId()],  # Auto-injected
) -> str:
    """Search with session context."""
    return session.search(query)

# When running:
my_tool.run({"query": "hello"}, injected_tool_args={"session": my_session})
# Or via invoke with config:
my_tool.invoke(
    ToolCall(name="my_tool", args={"query": "hello"}, id="call_123"),
    config=RunnableConfig(configurable={"session": my_session}),
)
```

### Exceptions

```python { .api }
class ToolException(Exception):
    """Exception raised by a tool to signal an error.

    When raise_error=False, the error is caught and returned as a string
    (controlled by handle_tool_error on BaseTool).
    """


class SchemaAnnotationError(TypeError):
    """Raised when a tool has an invalid args_schema annotation."""
```

### Tool Rendering Functions

Convert tools to text descriptions for use in prompts.

```python { .api }
def render_text_description(tools: list[BaseTool]) -> str:
    """Render tool names and descriptions as a formatted text string.

    Format: "tool_name: description"
    """

def render_text_description_and_args(tools: list[BaseTool]) -> str:
    """Render tool names, descriptions, and argument schemas as text.

    Includes the JSON schema for each tool's arguments.
    """

ToolsRenderer = Callable[[list[BaseTool]], str]
```

### Retriever Tool

```python { .api }
def create_retriever_tool(
    retriever: BaseRetriever,
    name: str,
    description: str,
    *,
    document_prompt: BasePromptTemplate | None = None,
    document_separator: str = "\n\n",
) -> Tool:
    """Create a Tool from a retriever.

    Args:
        retriever: The retriever to use.
        name: Tool name.
        description: Tool description.
        document_prompt: Template for formatting individual documents.
        document_separator: Separator between documents.

    Returns:
        Tool that queries the retriever and returns formatted documents.
    """

RetrieverInput = str  # The tool's input type
```

### Schema Generation

```python { .api }
def create_schema_from_function(
    model_name: str,
    func: Callable,
    filter_args: Sequence[str] | None = None,
    parse_docstring: bool = False,
    error_on_invalid_docstring: bool = False,
    include_injected: bool = True,
) -> type[BaseModel]:
    """Generate a Pydantic schema from a function's type annotations.

    Args:
        model_name: Name for the generated model class.
        func: Function to generate schema from.
        filter_args: Argument names to exclude from schema.
        parse_docstring: Parse Google/NumPy-style docstring for descriptions.
        error_on_invalid_docstring: Raise on invalid docstring format.
        include_injected: Include InjectedToolArg parameters in schema.
    """

def _get_runnable_config_param(func: Callable) -> str | None:
    """Return the parameter name that accepts RunnableConfig, if any."""

def convert_runnable_to_tool(
    runnable: Runnable,
    args_schema: type[BaseModel] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
) -> BaseTool:
    """Convert a Runnable to a BaseTool.

    Args:
        runnable: Runnable to convert.
        args_schema: Pydantic schema for tool arguments.
        name: Tool name (defaults to runnable's name).
        description: Tool description.
    """

ArgsSchema = type[BaseModel]  # Type alias for tool schema type

FILTERED_ARGS: frozenset[str]  # Arg names excluded from schemas (e.g. "self", "cls")
```

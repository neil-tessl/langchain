# Output Parsers

Output parsers transform raw LLM text/generation output into structured data. All are `Runnable`, supporting streaming and async.

> **Note**: For models supporting native structured output, prefer `model.with_structured_output(schema)` over output parsers.

## Capabilities

### Base Classes

```python { .api }
class BaseLLMOutputParser(ABC, Generic[T]):
    """Lowest-level base for parsing LLM outputs."""

    def parse_result(
        self,
        result: list[Generation],
        *,
        partial: bool = False,
    ) -> T:
        """Parse a list of Generation objects.

        Args:
            result: List of Generation objects to parse.
            partial: If True, attempt partial parse (for streaming).
        """

    async def aparse_result(
        self,
        result: list[Generation],
        *,
        partial: bool = False,
    ) -> T:
        """Async version of parse_result."""


class BaseGenerationOutputParser(
    BaseLLMOutputParser[T],
    RunnableSerializable[str | BaseMessage, T],
):
    """Output parser that works on Generation objects (not just text).

    Useful when you need access to generation metadata.
    """


class BaseOutputParser(BaseGenerationOutputParser[T], ABC):
    """Standard output parser for text strings.

    Most output parsers inherit from this class.
    """

    def parse(self, text: str) -> T:
        """Parse the LLM output text.

        Args:
            text: Raw text from the LLM.

        Returns:
            Parsed output of type T.

        Raises:
            OutputParserException: If parsing fails.
        """

    async def aparse(self, text: str) -> T:
        """Async version of parse."""

    def parse_with_prompt(
        self,
        completion: str,
        prompt: PromptValue,
    ) -> T:
        """Parse with access to the original prompt.

        Override for parsers that need prompt context to fix malformed output.
        """

    def get_format_instructions(self) -> str:
        """Return instructions to add to prompt for correct format."""


class BaseTransformOutputParser(BaseOutputParser[T]):
    """Output parser that supports streaming transformation."""

    def transform(
        self,
        input: Iterator[str | BaseMessage],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Iterator[T]:
        """Stream and transform input chunks."""

    async def atransform(
        self,
        input: AsyncIterator[str | BaseMessage],
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[T]:
        """Async streaming transform."""


class BaseCumulativeTransformOutputParser(BaseTransformOutputParser[T]):
    """Output parser that accumulates stream and re-parses on each chunk.

    Fields:
        diff: bool = False - If True, yield only diffs between chunks (JSON parsers).
    """
    diff: bool = False
```

### String Output Parser

```python { .api }
class StrOutputParser(BaseTransformOutputParser[str]):
    """Simple parser that returns the model output as a plain string.

    Extracts text from AIMessage, BaseMessage, or string inputs.
    Supports streaming natively.

    Returns:
        str: The raw text content of the model output.
    """

    def parse(self, text: str) -> str: ...
```

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
# In a chain:
chain = prompt | model | StrOutputParser()
result = chain.invoke({"question": "Hello"})  # Returns str
```

### JSON Output Parsers

```python { .api }
class JsonOutputParser(BaseCumulativeTransformOutputParser[Any]):
    """Parses JSON from LLM output (handles markdown code fences).

    Args:
        pydantic_object: Optional Pydantic class to validate against.

    Returns:
        dict | list | Pydantic model instance

    Raises:
        OutputParserException: If JSON cannot be extracted or parsed.
    """

    pydantic_object: type[BaseModel] | None = None

    def parse(self, text: str) -> Any:
        """Extract and parse JSON from text. Handles ```json ... ``` fences."""

    def get_format_instructions(self) -> str:
        """Returns instructions to output valid JSON."""


SimpleJsonOutputParser = JsonOutputParser  # Alias
```

```python
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel

class Response(BaseModel):
    answer: str
    confidence: float

parser = JsonOutputParser(pydantic_object=Response)
chain = prompt | model | parser
# Returns Response(answer="...", confidence=0.9)
```

### Pydantic Output Parser

```python { .api }
class PydanticOutputParser(BaseOutputParser[T]):
    """Parses LLM output into a Pydantic model instance.

    Args:
        pydantic_object: The Pydantic BaseModel class to parse into.

    Returns:
        An instance of pydantic_object.

    Raises:
        OutputParserException: If JSON parsing fails or validation fails.
    """

    pydantic_object: type[T]

    def parse(self, text: str) -> T:
        """Parse JSON text and validate against pydantic_object schema."""

    def get_format_instructions(self) -> str:
        """Returns instructions including the JSON schema for pydantic_object."""
```

### List Output Parsers

```python { .api }
class ListOutputParser(BaseTransformOutputParser[list[str]], ABC):
    """Abstract base for list-producing parsers."""


class CommaSeparatedListOutputParser(ListOutputParser):
    """Parses a comma-separated list from LLM output.

    Returns:
        list[str]: Stripped items split by comma.
    """

    def parse(self, text: str) -> list[str]:
        """Split text by comma and strip whitespace."""

    def get_format_instructions(self) -> str:
        """Returns 'Your response should be a list of comma separated values...'"""


class MarkdownListOutputParser(ListOutputParser):
    """Parses a Markdown bullet list from LLM output.

    Handles - and * bullet points.

    Returns:
        list[str]: List items without bullet characters.
    """

    def parse(self, text: str) -> list[str]: ...


class NumberedListOutputParser(ListOutputParser):
    """Parses a numbered list from LLM output (1. item, 2. item, etc.).

    Returns:
        list[str]: List items without numbering.
    """

    def parse(self, text: str) -> list[str]: ...
```

### XML Output Parser

```python { .api }
class XMLOutputParser(BaseCumulativeTransformOutputParser[dict]):
    """Parses XML-formatted LLM output into a nested dict.

    Args:
        tags: list[str] | None - Expected XML tags (used in format instructions).
        encoding_matcher: re.Pattern | None - Pattern to match encoding declarations.

    Returns:
        dict: Nested dict structure mirroring the XML.
    """

    tags: list[str] | None = None
    encoding_matcher: Any = None

    def parse(self, text: str) -> dict:
        """Extract and parse XML from text (handles <root> wrappers)."""

    def get_format_instructions(self) -> str:
        """Returns instructions to wrap output in XML tags."""
```

### Tool-Calling Output Parsers

These parse OpenAI-style tool call responses from AIMessages.

```python { .api }
class JsonOutputToolsParser(BaseCumulativeTransformOutputParser[Any]):
    """Parses tool calls from AIMessage to list of dicts.

    Args:
        first_tool_only: bool = False - Return only first tool call result.
        args_only: bool = False - Return only the args dict, not the full call.
        return_id: bool = False - Include tool call ID in output.

    Returns:
        list[dict] with keys "type" (tool name) and "args" (parsed args dict).
        Or first dict if first_tool_only=True.
    """

    first_tool_only: bool = False
    args_only: bool = False
    return_id: bool = False


class JsonOutputKeyToolsParser(JsonOutputToolsParser):
    """Parses tool calls, filtering by tool name.

    Args:
        key_name: str - Only include tool calls with this name.
        first_tool_only: bool = False
        return_id: bool = False
    """

    key_name: str


class PydanticToolsParser(BaseCumulativeTransformOutputParser[Any]):
    """Parses tool calls from AIMessage into Pydantic model instances.

    Args:
        tools: list[type[BaseModel]] - Pydantic classes matching tool names.
        first_tool_only: bool = False - Return only first result.

    Returns:
        list[BaseModel] instances or single instance if first_tool_only=True.
    """

    tools: list[type[BaseModel]]
    first_tool_only: bool = False
```

```python
from langchain_core.output_parsers import PydanticToolsParser
from pydantic import BaseModel

class GetWeather(BaseModel):
    city: str
    unit: str = "celsius"

class SearchWeb(BaseModel):
    query: str

# Use with a model that has these tools bound:
model_with_tools = model.bind_tools([GetWeather, SearchWeb])
parser = PydanticToolsParser(tools=[GetWeather, SearchWeb])
chain = model_with_tools | parser
results = chain.invoke("What's the weather in Paris and latest AI news?")
# Returns [GetWeather(city="Paris", unit="celsius"), SearchWeb(query="latest AI news")]
```

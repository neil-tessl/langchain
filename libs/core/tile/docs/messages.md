# Messages

Messages are the primary data type for chat model interactions. All messages extend `BaseMessage` and carry `content` (string or list of content blocks) and a `type` identifier.

## Capabilities

### Base Message Classes

```python { .api }
class BaseMessage(Serializable):
    """Base class for all messages.

    Fields:
        content: str | list[str | dict] - Message content. Either a string or a
                 list of content blocks (for multimodal messages).
        type: str - Message type identifier (set by subclasses).
        id: str | None - Optional unique message identifier.
        name: str | None - Optional sender name.
        additional_kwargs: dict - Extra kwargs passed to model provider.
        response_metadata: dict - Metadata from model response.
    """

    content: str | list[str | dict]
    type: str
    id: str | None
    name: str | None
    additional_kwargs: dict
    response_metadata: dict

    @property
    def content_blocks(self) -> list[ContentBlock]:
        """Return content as list of typed content blocks."""

    @property
    def text(self) -> str:
        """Return text content as a string (concatenates all text blocks)."""

    def pretty_repr(self, html: bool = False) -> str:
        """Return a human-readable representation."""

    def pretty_print(self) -> None:
        """Print a human-readable representation."""

    def __add__(self, other: Any) -> ChatPromptTemplate:
        """Support + operator to create a ChatPromptTemplate."""


class BaseMessageChunk(BaseMessage):
    """Base for streaming message chunks. Supports + operator for merging."""

    def __add__(self, other: Any) -> BaseMessageChunk:
        """Merge with another chunk of same type."""
```

### Message Types

```python { .api }
class HumanMessage(BaseMessage):
    """Message from a human user.

    Fields:
        content: str | list - Text or multimodal content.
        type: Literal["human"] = "human"
    """
    type: Literal["human"] = "human"

class HumanMessageChunk(HumanMessage, BaseMessageChunk):
    """Streaming chunk of a HumanMessage."""
    type: Literal["HumanMessageChunk"] = "HumanMessageChunk"


class AIMessage(BaseMessage):
    """Message from an AI assistant.

    Fields:
        content: str | list - Response content (text or multimodal).
        type: Literal["ai"] = "ai"
        tool_calls: list[ToolCall] - Parsed tool calls from the model.
        invalid_tool_calls: list[InvalidToolCall] - Tool calls that failed parsing.
        usage_metadata: UsageMetadata | None - Token usage information.
    """
    type: Literal["ai"] = "ai"
    tool_calls: list[ToolCall] = []
    invalid_tool_calls: list[InvalidToolCall] = []
    usage_metadata: UsageMetadata | None = None

class AIMessageChunk(AIMessage, BaseMessageChunk):
    """Streaming chunk of an AIMessage.

    Accumulate with + operator to build the full AIMessage.
    """
    type: Literal["AIMessageChunk"] = "AIMessageChunk"


class SystemMessage(BaseMessage):
    """System prompt message.

    Fields:
        content: str | list - System instructions.
        type: Literal["system"] = "system"
    """
    type: Literal["system"] = "system"

class SystemMessageChunk(SystemMessage, BaseMessageChunk):
    type: Literal["SystemMessageChunk"] = "SystemMessageChunk"


class ToolMessage(BaseMessage):
    """Result of a tool call.

    Fields:
        content: str | list - Tool output.
        type: Literal["tool"] = "tool"
        tool_call_id: str - ID matching the tool_call in the preceding AIMessage.
        status: Literal["success", "error"] = "success"
        artifact: Any - Raw artifact from tool (e.g., image bytes, dataframe).
                        Used when response_format="content_and_artifact" in BaseTool.
    """
    type: Literal["tool"] = "tool"
    tool_call_id: str
    status: Literal["success", "error"] = "success"
    artifact: Any = None

class ToolMessageChunk(ToolMessage, BaseMessageChunk):
    type: Literal["ToolMessageChunk"] = "ToolMessageChunk"


class FunctionMessage(BaseMessage):
    """Legacy function calling message (use ToolMessage for new code).

    Fields:
        content: str - Function output.
        type: Literal["function"] = "function"
        name: str - Name of the function that was called.
    """
    type: Literal["function"] = "function"
    name: str

class FunctionMessageChunk(FunctionMessage, BaseMessageChunk):
    type: Literal["FunctionMessageChunk"] = "FunctionMessageChunk"


class ChatMessage(BaseMessage):
    """Message with an explicit role (for models supporting arbitrary roles).

    Fields:
        role: str - The role string.
        type: Literal["chat"] = "chat"
    """
    type: Literal["chat"] = "chat"
    role: str

class ChatMessageChunk(ChatMessage, BaseMessageChunk):
    type: Literal["ChatMessageChunk"] = "ChatMessageChunk"


class RemoveMessage(BaseMessage):
    """Marker message to remove a message with a given id from history.

    Used with message modifiers in stateful chains.
    Fields:
        type: Literal["remove"] = "remove"
        id: str - ID of the message to remove.
    """
    type: Literal["remove"] = "remove"
```

**Creating messages:**

```python
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

# Simple string content
human = HumanMessage(content="Hello!")
ai = AIMessage(content="Hello! How can I help?")
system = SystemMessage(content="You are a helpful assistant.")

# Tool result
tool_result = ToolMessage(
    content="The weather is sunny and 72°F.",
    tool_call_id="call_abc123",
)

# Multimodal content (image + text)
human_with_image = HumanMessage(content=[
    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}},
    {"type": "text", "text": "What's in this image?"},
])
```

### Type Alias

```python { .api }
AnyMessage = HumanMessage | AIMessage | SystemMessage | ToolMessage | FunctionMessage | ChatMessage

MessageLikeRepresentation = (
    BaseMessage
    | tuple[str, str | list]  # (role, content) where role is "human"/"ai"/"system"/"tool"
    | dict[str, Any]  # {"role": ..., "content": ...}
    | str              # Treated as HumanMessage
)
```

### Content Block Types

Used in multimodal message content (list items in `content` field).

```python { .api }
class TextContentBlock(TypedDict):
    """Plain text content block."""
    type: Literal["text"]
    text: str

class ImageContentBlock(TypedDict):
    """Image content block. Accepts URL or base64 data."""
    type: Literal["image_url"]
    image_url: dict  # {"url": str, "detail"?: "auto"|"low"|"high"}
    # OR provider-native format:
    # type: "image", source: {"type": "base64"|"url", "data"?: str, "url"?: str, "media_type"?: str}

class AudioContentBlock(TypedDict):
    """Audio content block (OpenAI-style)."""
    type: Literal["input_audio"]
    input_audio: dict  # {"data": str (base64), "format": "mp3"|"wav"}

class VideoContentBlock(TypedDict):
    """Video content block."""
    type: Literal["video"]
    # provider-specific fields

class FileContentBlock(TypedDict):
    """File content block."""
    type: Literal["file"]
    # provider-specific fields

class DataContentBlock(TypedDict):
    """Generic data content block with MIME type."""
    type: Literal["media"]
    data: str       # base64 encoded
    mime_type: str  # e.g., "image/jpeg", "application/pdf"
    id: str | None

class PlainTextContentBlock(TypedDict):
    """Provider-agnostic plain text block."""
    type: Literal["text"]
    text: str

class ReasoningContentBlock(TypedDict):
    """Reasoning/thinking content (e.g., Claude extended thinking)."""
    type: Literal["reasoning"]
    thinking: str | None
    signature: str | None

class NonStandardContentBlock(TypedDict):
    """Non-standard content block from a provider."""
    type: str  # provider-specific

class ToolCall(TypedDict):
    """A tool call request from an AI model."""
    name: str
    args: dict[str, Any]
    id: str | None
    type: NotRequired[Literal["tool_call"]]

class ToolCallChunk(TypedDict):
    """Streaming chunk of a tool call."""
    name: str | None
    args: str | None
    id: str | None
    index: int | None
    type: NotRequired[Literal["tool_call_chunk"]]

class InvalidToolCall(TypedDict):
    """Tool call that failed to parse."""
    name: str | None
    args: str | None
    id: str | None
    error: str | None
    type: NotRequired[Literal["invalid_tool_call"]]

class ServerToolCall(TypedDict):
    """Server-side tool call (e.g., web search, code execution)."""
    type: str  # e.g., "web_search"
    id: str
    input: dict

class ServerToolCallChunk(TypedDict):
    """Streaming chunk of a server tool call."""
    type: str
    id: str | None
    input: str | None
    index: int | None

class ServerToolResult(TypedDict):
    """Result from a server-side tool."""
    type: str
    id: str
    content: Any

ContentBlock = (
    TextContentBlock | ImageContentBlock | AudioContentBlock | VideoContentBlock |
    FileContentBlock | DataContentBlock | PlainTextContentBlock | ReasoningContentBlock |
    ToolCall | ToolCallChunk | InvalidToolCall | ServerToolCall | ServerToolCallChunk |
    ServerToolResult | NonStandardContentBlock
)
```

### Usage and Token Metadata

```python { .api }
class UsageMetadata(TypedDict):
    """Token usage metadata from an LLM response."""
    input_tokens: int
    output_tokens: int
    total_tokens: int
    input_token_details: InputTokenDetails | None  # NotRequired
    output_token_details: OutputTokenDetails | None  # NotRequired
    cache_read_input_tokens: int | None  # NotRequired
    cache_creation_input_tokens: int | None  # NotRequired

class InputTokenDetails(TypedDict, total=False):
    """Breakdown of input token counts."""
    audio: int       # Tokens in audio inputs
    cache_read: int  # Tokens read from cache
    cache_creation: int  # Tokens written to cache
    reasoning: int   # Tokens in reasoning

class OutputTokenDetails(TypedDict, total=False):
    """Breakdown of output token counts."""
    audio: int       # Tokens in audio output
    reasoning: int   # Tokens in reasoning output
```

### Annotation Types

```python { .api }
class Citation(TypedDict):
    """A citation within an annotation."""
    type: str
    # provider-specific fields

class Annotation(TypedDict):
    """An inline annotation in an AIMessage."""
    type: str
    # provider-specific fields

class NonStandardAnnotation(TypedDict):
    """Non-standard annotation from a provider."""
    type: str
```

### Message Utility Functions

```python { .api }
def get_buffer_string(
    messages: Sequence[BaseMessage],
    human_prefix: str = "Human",
    ai_prefix: str = "AI",
) -> str:
    """Format messages as a human-readable string.

    Args:
        messages: List of messages to format.
        human_prefix: Prefix for human messages (default "Human").
        ai_prefix: Prefix for AI messages (default "AI").

    Returns:
        Formatted string with each message on its own line.
    """

def merge_content(
    first_content: str | list[str | dict],
    *contents: str | list[str | dict],
) -> str | list[str | dict]:
    """Merge content from multiple message chunks into one.

    Used when accumulating streaming chunks.
    """

def message_to_dict(message: BaseMessage) -> dict:
    """Convert a message to a serializable dict."""

def messages_to_dict(messages: Sequence[BaseMessage]) -> list[dict]:
    """Convert a list of messages to serializable dicts."""

def messages_from_dict(messages: Sequence[dict]) -> list[BaseMessage]:
    """Reconstruct messages from serialized dicts."""

def _message_from_dict(message: dict) -> BaseMessage:
    """Reconstruct a single message from a dict."""

def convert_to_messages(
    messages: Sequence[MessageLikeRepresentation],
) -> list[BaseMessage]:
    """Convert various representations to BaseMessage objects.

    Accepts: BaseMessage instances, (role, content) tuples,
    {"role": ..., "content": ...} dicts, or plain strings (treated as HumanMessage).
    """

def convert_to_openai_messages(
    messages: Sequence[MessageLikeRepresentation],
    *,
    text_format: Literal["string", "block"] = "string",
    merge_runs: bool = False,
) -> list[dict]:
    """Convert LangChain messages to OpenAI API message format.

    Args:
        messages: Messages to convert.
        text_format: "string" for plain text content, "block" for content blocks.
        merge_runs: Merge consecutive messages of same role.

    Returns:
        List of dicts in OpenAI message format.
    """

def convert_to_openai_image_block(block: ImageContentBlock) -> dict:
    """Convert an ImageContentBlock to OpenAI image_url format."""

def convert_to_openai_data_block(block: DataContentBlock) -> dict:
    """Convert a DataContentBlock to OpenAI data URL format."""

def filter_messages(
    messages: Sequence[BaseMessage] | Runnable,
    *,
    include_types: Sequence[type[BaseMessage] | str] | None = None,
    exclude_types: Sequence[type[BaseMessage] | str] | None = None,
    include_ids: Sequence[str] | None = None,
    exclude_ids: Sequence[str] | None = None,
    include_names: Sequence[str] | None = None,
    exclude_names: Sequence[str] | None = None,
) -> list[BaseMessage] | Runnable:
    """Filter messages by type, id, or name.

    When passed a Runnable, returns a Runnable.
    When passed a list, returns filtered list.
    """

def merge_message_runs(
    messages: Sequence[BaseMessage] | Runnable,
    *,
    chunk_separator: str = "\n",
) -> list[BaseMessage] | Runnable:
    """Merge consecutive messages of the same type into one.

    Useful for cleaning up message histories with redundant messages.
    """

def trim_messages(
    messages: Sequence[BaseMessage] | Runnable,
    *,
    max_tokens: int,
    token_counter: BaseChatModel | Callable[[list[BaseMessage]], int],
    strategy: Literal["first", "last"] = "last",
    allow_partial: bool = False,
    end_on: str | type[BaseMessage] | Sequence[str | type[BaseMessage]] | None = None,
    start_on: str | type[BaseMessage] | Sequence[str | type[BaseMessage]] | None = None,
    include_system: bool = False,
    text_splitter: Callable[[str], list[str]] | None = None,
) -> list[BaseMessage] | Runnable:
    """Trim messages to fit within a token budget.

    Args:
        messages: Messages to trim (or Runnable for composition).
        max_tokens: Maximum number of tokens to keep.
        token_counter: Function or chat model to count tokens.
        strategy: "last" keeps most recent messages; "first" keeps oldest.
        allow_partial: If True, split messages at token boundary.
        end_on: Only keep messages up to (and including) this type.
        start_on: Only keep messages starting from this type.
        include_system: Always include SystemMessage if present.
        text_splitter: Function to split message text when allow_partial=True.

    Returns:
        Trimmed list of messages (or Runnable if input was Runnable).
    """

def message_chunk_to_message(chunk: BaseMessage) -> BaseMessage:
    """Convert a *Chunk message type to its non-chunk counterpart."""

def is_data_content_block(block: Any) -> bool:
    """Check if a content block is a DataContentBlock."""

def ensure_id(message: BaseMessage) -> BaseMessage:
    """Return message with a guaranteed id (generates UUID if missing)."""

# Constants exported for LC serialization internals
LC_AUTO_PREFIX: str
LC_ID_PREFIX: str
```

# Language Models

langchain-core defines abstract base classes for language models. Providers implement these to integrate with the LangChain ecosystem. There are two main types: chat models (return `AIMessage`) and LLMs (return `str`).

## Capabilities

### Base Language Model

The root abstract class for all language models.

```python { .api }
class BaseLanguageModel(RunnableSerializable[LanguageModelInput, LanguageModelOutput], ABC):
    """Abstract base for all language models.

    Fields:
        cache: bool | None - Whether to cache results. Uses global cache if True.
        verbose: bool - Whether to print verbose output.
        callbacks: Callbacks - Default callbacks.
        tags: list[str] - Default tags.
        metadata: dict - Default metadata.
        custom_get_token_ids: Callable[[str], list[int]] | None - Custom tokenizer.
        callback_manager: CallbackManager | None - Deprecated.
        rate_limiter: BaseRateLimiter | None - Rate limiter for API calls.
        disable_streaming: bool | Literal["tool_calling"] - Disable streaming behavior.
    """

    def generate_prompt(
        self,
        prompts: list[PromptValue],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate output from a list of PromptValues."""

    async def agenerate_prompt(
        self,
        prompts: list[PromptValue],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Async version of generate_prompt."""

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        """Return a Runnable that produces structured output matching schema.

        Args:
            schema: Target schema. Can be a Pydantic class, TypedDict, JSON schema dict,
                    or OpenAI tool/function schema dict.
            include_raw: If True, return dict with keys 'raw', 'parsed', 'parsing_error'.
                         If False (default), return just the parsed value.

        Returns:
            Runnable that produces parsed output or dict with raw/parsed/error.
        """

    def get_token_ids(self, text: str) -> list[int]:
        """Return token IDs for the given text."""

    def get_num_tokens(self, text: str) -> int:
        """Return the number of tokens in the given text."""

    def get_num_tokens_from_messages(self, messages: list[BaseMessage]) -> int:
        """Return the number of tokens in the given messages."""

    @property
    def InputType(self) -> TypeAlias:
        """Return the input type (LanguageModelInput)."""

# Type aliases
LanguageModelInput = str | BaseMessage | Sequence[MessageLikeRepresentation] | PromptValue
LanguageModelLike = Runnable[LanguageModelInput, BaseMessage]
LanguageModelOutput = BaseMessage | str
```

### Chat Models

`BaseChatModel` is the base for all chat models. Providers implement `_generate` and optionally `_stream`.

```python { .api }
class BaseChatModel(BaseLanguageModel[AIMessage], ABC):
    """Base class for chat models.

    Implements the Runnable protocol for sync/async, batch, and streaming.
    Providers implement _generate() and optionally _stream(), _agenerate(), _astream().

    Fields (in addition to BaseLanguageModel fields):
        model_name: str | None - Model identifier (implementation-specific).
        temperature: float | None - Sampling temperature.
        max_tokens: int | None - Max tokens to generate.
        stop: list[str] | None - Stop sequences.
    """

    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        """Invoke the chat model and return an AIMessage."""

    async def ainvoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AIMessage:
        """Async invoke."""

    def stream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> Iterator[AIMessageChunk]:
        """Stream AIMessageChunks."""

    async def astream(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[AIMessageChunk]:
        """Async stream."""

    def generate(
        self,
        messages: list[list[BaseMessage]],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        *,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        run_name: str | None = None,
        run_id: uuid.UUID | None = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate for a batch of message lists. Returns LLMResult."""

    async def agenerate(
        self,
        messages: list[list[BaseMessage]],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Async generate."""

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        """Bind tools for the model to call.

        Args:
            tools: List of tools. Each can be a dict (OpenAI schema), a type
                   (Pydantic/TypedDict class), a callable, or a BaseTool.
            tool_choice: "auto", "any", "none", or a specific tool name.

        Returns:
            Runnable that returns AIMessage with tool_calls populated.
        """

    def with_structured_output(
        self,
        schema: dict[str, Any] | type,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        """Return Runnable producing structured output matching schema.

        Args:
            schema: Pydantic class, TypedDict, JSON schema dict, or OpenAI tool schema.
            include_raw: If True, return dict {"raw": msg, "parsed": obj, "parsing_error": err}.
                         If False, return just the parsed object.
        """

    # Abstract methods (implement in subclass):
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult: ...
    # Optional: _stream, _agenerate, _astream

    @property
    def _llm_type(self) -> str:
        """String identifier for this LLM type (used for serialization)."""

    def _get_ls_params(
        self,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> LangSmithParams:
        """Return LangSmith tracing parameters."""
```

**Implementing a chat model:**

```python
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

class MyModel(BaseChatModel):
    model_name: str = "my-model"

    @property
    def _llm_type(self) -> str:
        return "my-model"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager=None,
        **kwargs,
    ) -> ChatResult:
        # Call your API here
        response_text = call_api(messages, stop)
        message = AIMessage(content=response_text)
        generation = ChatGeneration(message=message)
        return ChatResult(generations=[generation])
```

### SimpleChatModel

Simplified base where you implement `_call` (string-in, string-out).

```python { .api }
class SimpleChatModel(BaseChatModel):
    """Simplified chat model where you implement _call.

    Implement _call(messages, stop, run_manager, **kwargs) -> str.
    """

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Return the model's response as a string."""
```

### Legacy LLMs

String-in, string-out language models (older API, still supported).

```python { .api }
class BaseLLM(BaseLanguageModel[str], ABC):
    """Base class for string-in, string-out LLMs.

    Providers implement _generate() or _call().
    """

    def invoke(
        self,
        input: LanguageModelInput,
        config: RunnableConfig | None = None,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> str:
        """Invoke and return string output."""

    async def ainvoke(self, input: LanguageModelInput, ...) -> str: ...

    def stream(self, input: LanguageModelInput, ...) -> Iterator[str]: ...

    def generate(
        self,
        prompts: list[str],
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
        **kwargs: Any,
    ) -> LLMResult:
        """Generate for multiple prompts. Returns LLMResult."""

    async def agenerate(self, prompts: list[str], ...) -> LLMResult: ...

    def predict(self, text: str, *, stop: list[str] | None = None, **kwargs: Any) -> str:
        """Generate from a single string prompt."""

    async def apredict(self, text: str, *, stop: list[str] | None = None, **kwargs: Any) -> str: ...

    def predict_messages(
        self, messages: list[BaseMessage], *, stop: list[str] | None = None, **kwargs: Any
    ) -> BaseMessage:
        """Generate from messages, returning an AIMessage."""

    # Abstract: _generate(prompts, stop, run_manager, **kwargs) -> LLMResult


class LLM(BaseLLM):
    """Simplified LLM where you implement _call.

    Implement _call(prompt, stop, run_manager, **kwargs) -> str.
    """

    def _call(
        self,
        prompt: str,
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> str:
        """Process a single string prompt and return string response."""
```

### LangSmith Parameters

```python { .api }
class LangSmithParams(TypedDict, total=False):
    """Parameters for LangSmith tracing of LM calls."""
    ls_provider: str       # e.g., "openai", "anthropic"
    ls_model_name: str     # e.g., "gpt-4"
    ls_model_type: Literal["chat", "llm"]
    ls_temperature: float | None
    ls_max_tokens: int | None
    ls_stop: list[str] | None
```

### Model Profile

TypedDict describing model capabilities (beta). `ModelProfileRegistry` is a type alias for `dict[str, ModelProfile]`.

Import: `from langchain_core.language_models.model_profile import ModelProfile, ModelProfileRegistry`

```python { .api }
class ModelProfile(TypedDict, total=False):
    """Profile describing capabilities and limits of a model.

    Beta feature — the format may change. All fields are optional (total=False).
    """
    # Input constraints
    max_input_tokens: int        # Maximum context window (tokens)
    text_inputs: bool            # Whether text inputs are supported
    image_inputs: bool           # Whether image inputs are supported
    image_url_inputs: bool       # Whether image URL inputs are supported
    pdf_inputs: bool             # Whether PDF inputs are supported
    audio_inputs: bool           # Whether audio inputs are supported
    video_inputs: bool           # Whether video inputs are supported
    image_tool_message: bool     # Whether images can be in tool messages
    pdf_tool_message: bool       # Whether PDFs can be in tool messages
    # Output constraints
    max_output_tokens: int       # Maximum output tokens
    reasoning_output: bool       # Whether reasoning/chain-of-thought is supported
    text_outputs: bool           # Whether text outputs are supported
    image_outputs: bool          # Whether image outputs are supported
    audio_outputs: bool          # Whether audio outputs are supported
    video_outputs: bool          # Whether video outputs are supported
    # Tool calling
    tool_calling: bool           # Whether tool calling is supported
    tool_choice: bool            # Whether tool choice is supported
    # Structured output
    structured_output: bool      # Whether native structured output is supported


ModelProfileRegistry = dict[str, ModelProfile]
"""Registry mapping model identifiers/names to their ModelProfile.

Type alias for dict[str, ModelProfile]. Partner libraries provide registries
mapping model names to their profiles.
"""
```

### Utility Functions

```python { .api }
def get_tokenizer() -> Any:
    """Return the default tokenizer (tiktoken gpt-4 encoding).

    Returns:
        tiktoken.Encoding object with encode/decode methods.
    """

def is_openai_data_block(block: Any) -> bool:
    """Check whether a content block is an OpenAI-style data URL block."""
```

### Fake Models (for Testing)

```python { .api }
class FakeListLLM(BaseLLM):
    """Fake LLM that returns predefined responses from a list.

    Args:
        responses: list[str] - Responses to return in order.
    """
    responses: list[str]

class FakeStreamingListLLM(FakeListLLM):
    """Fake LLM that streams responses character by character."""
    sleep: float | None = None

class FakeListChatModel(BaseChatModel):
    """Fake chat model returning AIMessages from a list.

    Args:
        responses: list[str] - Response strings to cycle through.
        sleep: float | None - Sleep time between responses.
    """
    responses: list[str]
    sleep: float | None = None

class FakeMessagesListChatModel(BaseChatModel):
    """Fake chat model returning pre-built BaseMessage objects.

    Args:
        responses: list[BaseMessage] - BaseMessage objects to return in sequence.
    """
    responses: list[BaseMessage]

class GenericFakeChatModel(BaseChatModel):
    """Configurable fake chat model for testing."""
    messages: Iterator[AIMessage]

class ParrotFakeChatModel(BaseChatModel):
    """Fake chat model that returns the last input message as-is (echoes input)."""
```

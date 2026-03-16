# langchain-core

langchain-core is the foundational library of the LangChain ecosystem, providing core abstractions and interfaces that all LangChain components depend upon. It defines the composable chain protocol (LCEL/Runnable), base classes for language models (chat models and LLMs), message types, prompt templates, output parsers, tools, retrievers, vector stores, embeddings, callbacks/tracing, and serialization.

## Package Information

- **Package Name**: langchain-core
- **Package Type**: pypi
- **Language**: Python
- **Version**: 1.2.19
- **Installation**: `pip install langchain-core`
- **Requires**: Python 3.10+, pydantic, langsmith, tenacity, jsonpatch, PyYAML, typing-extensions
- **Optional dependencies**: `numpy` (required by InMemoryVectorStore), `jinja2` (required for Jinja2 prompt templates), `defusedxml` (required by XMLOutputParser)

## Core Imports

```python
# LCEL / Runnable
from langchain_core.runnables import (
    Runnable, RunnableLambda, RunnableSequence, RunnableParallel,
    RunnablePassthrough, RunnableBranch, RunnableWithFallbacks,
    RunnableWithMessageHistory, RunnableConfig, chain,
)

# Language models
from langchain_core.language_models import BaseChatModel, BaseLLM

# Messages
from langchain_core.messages import (
    HumanMessage, AIMessage, SystemMessage, ToolMessage,
    BaseMessage, AIMessageChunk,
)

# Prompts
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

# Output parsers
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser

# Tools
from langchain_core.tools import BaseTool, tool

# Documents / Retrieval
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore, InMemoryVectorStore
from langchain_core.embeddings import Embeddings

# Callbacks
from langchain_core.callbacks import BaseCallbackHandler

# Globals
from langchain_core.globals import set_llm_cache, set_verbose, set_debug
```

## Basic Usage

```python
from langchain_core.runnables import RunnableLambda
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Build a simple LCEL chain using the | operator
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("human", "{question}"),
])

# Chain: prompt | model | parser
# (model is a BaseChatModel implementation from a provider package)
chain = prompt | model | StrOutputParser()

# Invoke synchronously
result = chain.invoke({"question": "What is 2+2?"})

# Invoke asynchronously
result = await chain.ainvoke({"question": "What is 2+2?"})

# Stream output
for chunk in chain.stream({"question": "What is 2+2?"}):
    print(chunk, end="", flush=True)

# Batch multiple inputs
results = chain.batch([
    {"question": "What is 2+2?"},
    {"question": "What is 3+3?"},
])
```

## Capabilities

### LCEL / Runnable Protocol

The LangChain Expression Language (LCEL) is the core composable interface. All components implement `Runnable`, supporting sync/async, batch, and streaming. Chains are built by composing runnables with `|`.

```python { .api }
class Runnable(ABC, Generic[Input, Output]):
    def invoke(self, input: Input, config: RunnableConfig | None = None, **kwargs) -> Output: ...
    async def ainvoke(self, input: Input, config: RunnableConfig | None = None, **kwargs) -> Output: ...
    def batch(self, inputs: list[Input], config: RunnableConfig | list[RunnableConfig] | None = None, *, return_exceptions: bool = False, **kwargs) -> list[Output]: ...
    async def abatch(self, inputs: list[Input], config: ..., *, return_exceptions: bool = False, **kwargs) -> list[Output]: ...
    def stream(self, input: Input, config: RunnableConfig | None = None, **kwargs) -> Iterator[Output]: ...
    async def astream(self, input: Input, config: RunnableConfig | None = None, **kwargs) -> AsyncIterator[Output]: ...
    async def astream_events(self, input: Any, config: RunnableConfig | None = None, *, version: Literal["v1", "v2"] = "v2", ...) -> AsyncIterator[StreamEvent]: ...
    def pipe(self, *others: Runnable | Callable, name: str | None = None) -> RunnableSerializable: ...
    def bind(self, **kwargs) -> Runnable[Input, Output]: ...
    def with_config(self, config: RunnableConfig | None = None, **kwargs) -> Runnable[Input, Output]: ...
    def with_retry(self, *, retry_if_exception_type=..., wait_exponential_jitter=True, stop_after_attempt=3) -> Runnable[Input, Output]: ...
    def with_fallbacks(self, fallbacks: Sequence[Runnable[Input, Output]], *, exceptions_to_handle=...) -> RunnableWithFallbacks[Input, Output]: ...
    def with_listeners(self, *, on_start=None, on_end=None, on_error=None) -> Runnable[Input, Output]: ...
    def map(self) -> Runnable[list[Input], list[Output]]: ...
    def pick(self, keys: str | list[str]) -> RunnableSerializable: ...
    def assign(self, **kwargs: Runnable | Callable) -> RunnableSerializable: ...
    def as_tool(self, name: str | None = None, description: str | None = None, arg_types: dict | None = None) -> BaseTool: ...
    @property
    def input_schema(self) -> type[BaseModel]: ...
    @property
    def output_schema(self) -> type[BaseModel]: ...
```

[LCEL / Runnables](./runnables.md)

### Language Models

Base classes for implementing and using chat models (returning `AIMessage`) and LLMs (returning `str`). Providers implement `BaseChatModel` or `BaseLLM`.

```python { .api }
class BaseChatModel(BaseLanguageModel[AIMessage], ABC):
    def invoke(self, input: LanguageModelInput, config: RunnableConfig | None = None, *, stop: list[str] | None = None, **kwargs) -> AIMessage: ...
    def stream(self, input: LanguageModelInput, config: RunnableConfig | None = None, *, stop: list[str] | None = None, **kwargs) -> Iterator[AIMessageChunk]: ...
    def bind_tools(self, tools: Sequence[dict | type | Callable | BaseTool], *, tool_choice: str | None = None, **kwargs) -> Runnable[LanguageModelInput, AIMessage]: ...
    def with_structured_output(self, schema: dict | type, *, include_raw: bool = False, **kwargs) -> Runnable[LanguageModelInput, dict | BaseModel]: ...
    def generate(self, messages: list[list[BaseMessage]], stop: list[str] | None = None, callbacks: Callbacks = None, **kwargs) -> LLMResult: ...
```

[Language Models](./language-models.md)

### Messages

Message types for chat-based interactions with LLMs. All messages have `content` and `type`.

```python { .api }
class HumanMessage(BaseMessage): ...
class AIMessage(BaseMessage):
    tool_calls: list[ToolCall]
    usage_metadata: UsageMetadata | None
class SystemMessage(BaseMessage): ...
class ToolMessage(BaseMessage):
    tool_call_id: str
    status: Literal["success", "error"]
    artifact: Any
class FunctionMessage(BaseMessage):
    name: str
```

[Messages](./messages.md)

### Prompts

Prompt template classes for formatting inputs to language models.

```python { .api }
class ChatPromptTemplate(BaseChatPromptTemplate):
    @classmethod
    def from_messages(cls, messages: Sequence[MessageLikeRepresentation | BaseMessagePromptTemplate]) -> ChatPromptTemplate: ...
    def invoke(self, input: dict, config: RunnableConfig | None = None) -> ChatPromptValue: ...

class PromptTemplate(StringPromptTemplate):
    template: str
    template_format: Literal["f-string", "jinja2", "mustache"] = "f-string"
    @classmethod
    def from_template(cls, template: str, **kwargs) -> PromptTemplate: ...
```

[Prompts](./prompts.md)

### Output Parsers

Parse LLM text output into structured data.

```python { .api }
class StrOutputParser(BaseTransformOutputParser[str]):
    def parse(self, text: str) -> str: ...

class JsonOutputParser(BaseCumulativeTransformOutputParser[Any]):
    def parse(self, text: str) -> Any: ...

class PydanticOutputParser(BaseOutputParser[T]):
    pydantic_object: type[T]
    def parse(self, text: str) -> T: ...
```

[Output Parsers](./output-parsers.md)

### Tools

Framework for defining and using tools that LLM agents can call.

```python { .api }
class BaseTool(RunnableSerializable[str | dict | ToolCall, Any]):
    name: str
    description: str
    args_schema: type[BaseModel] | None
    return_direct: bool
    handle_tool_error: bool | str | Callable | None
    response_format: Literal["content", "content_and_artifact"]
    def run(self, tool_input: str | dict, verbose: bool | None = None, callbacks: Callbacks = None, **kwargs) -> Any: ...
    async def arun(self, tool_input: str | dict, ...) -> Any: ...

def tool(func: Callable | None = None, name: str | None = None, description: str | None = None, *, args_schema: type[BaseModel] | None = None, return_direct: bool = False, ...) -> BaseTool | Callable: ...
```

[Tools](./tools.md)

### Documents, Retrievers & Vector Stores

Core abstractions for RAG: document representation, retrieval, and vector similarity search.

```python { .api }
class Document(Serializable):
    page_content: str
    metadata: dict
    id: str | None

class BaseRetriever(RunnableSerializable[str, list[Document]], ABC):
    def invoke(self, input: str, config: RunnableConfig | None = None) -> list[Document]: ...
    def get_relevant_documents(self, query: str, *, callbacks: Callbacks = None, **kwargs) -> list[Document]: ...

class VectorStore(ABC):
    def add_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None, **kwargs) -> list[str]: ...
    def similarity_search(self, query: str, k: int = 4, **kwargs) -> list[Document]: ...
    def as_retriever(self, **kwargs) -> VectorStoreRetriever: ...
```

[Documents, Retrievers & Vector Stores](./retrieval.md)

### Embeddings

Abstract interface for text embedding models.

```python { .api }
class Embeddings(ABC):
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...
    async def aembed_query(self, text: str) -> list[float]: ...
```

[Documents, Retrievers & Vector Stores](./retrieval.md)

### Callbacks & Tracing

Event-based lifecycle hooks for monitoring and tracing runs.

```python { .api }
class BaseCallbackHandler:
    def on_llm_start(self, serialized: dict, prompts: list[str], **kwargs) -> None: ...
    def on_chat_model_start(self, serialized: dict, messages: list[list[BaseMessage]], **kwargs) -> None: ...
    def on_llm_new_token(self, token: str, **kwargs) -> None: ...
    def on_llm_end(self, response: LLMResult, **kwargs) -> None: ...
    def on_chain_start(self, serialized: dict, inputs: dict, **kwargs) -> None: ...
    def on_chain_end(self, outputs: dict, **kwargs) -> None: ...
    def on_tool_start(self, serialized: dict, input_str: str, **kwargs) -> None: ...
    def on_tool_end(self, output: Any, **kwargs) -> None: ...
    def on_custom_event(self, name: str, data: Any, **kwargs) -> None: ...
```

[Callbacks & Tracing](./callbacks.md)

### Indexing & Stores

Document indexing with deduplication, key-value stores, and LLM response caching.

```python { .api }
def index(docs_source, record_manager: RecordManager, vector_store: VectorStore, *, batch_size: int = 100, cleanup: Literal["incremental", "full"] | None = None, source_id_key: str | Callable | None = None, force_update: bool = False) -> IndexingResult: ...

class BaseStore(ABC, Generic[K, V]):
    def mget(self, keys: Sequence[K]) -> list[V | None]: ...
    def mset(self, key_value_pairs: Sequence[tuple[K, V]]) -> None: ...
    def mdelete(self, keys: Sequence[K]) -> None: ...

class BaseCache(ABC):
    def lookup(self, prompt: str, llm_string: str) -> Sequence[Generation] | None: ...
    def update(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None: ...
```

[Indexing, Stores & Caches](./indexing-stores.md)

### Serialization

Framework for serializing/deserializing LangChain objects to/from JSON.

```python { .api }
class Serializable(BaseModel, ABC):
    @classmethod
    def is_lc_serializable(cls) -> bool: ...
    @classmethod
    def get_lc_namespace(cls) -> list[str]: ...
    def to_json(self) -> SerializedConstructor | SerializedNotImplemented: ...

def dumps(obj: Serializable, *, pretty: bool = False) -> str: ...
def loads(text: str, *, secrets_map: dict | None = None, valid_namespaces: list[str] | None = None, secrets_from_env: bool = True) -> Any: ...
def dumpd(obj: Serializable) -> dict: ...
def load(text: str, ...) -> Any: ...
```

[Serialization, Globals & Utilities](./utilities.md)

### Global Settings & Utilities

```python { .api }
def set_verbose(value: bool) -> None: ...
def get_verbose() -> bool: ...
def set_debug(value: bool) -> None: ...
def get_debug() -> bool: ...
def set_llm_cache(value: BaseCache | None) -> None: ...
def get_llm_cache() -> BaseCache | None: ...
```

[Serialization, Globals & Utilities](./utilities.md)

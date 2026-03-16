# Documents, Retrievers & Vector Stores

Core abstractions for retrieval-augmented generation (RAG): document representation, retrieval interfaces, vector stores, and embeddings.

## Capabilities

### Document

The fundamental data unit for RAG workflows.

```python { .api }
class Document(Serializable):
    """Represents a piece of text with metadata.

    Fields:
        page_content: str - The text content of the document.
        metadata: dict - Arbitrary metadata (source, page, date, etc.).
        id: str | None = None - Optional unique identifier.
        type: Literal["Document"] = "Document"
    """

    page_content: str
    metadata: dict = {}
    id: str | None = None
    type: Literal["Document"] = "Document"

    def __eq__(self, other: Any) -> bool:
        """Compare documents by page_content and metadata."""
```

```python
from langchain_core.documents import Document

doc = Document(
    page_content="LangChain is a framework for building LLM applications.",
    metadata={"source": "docs.langchain.com", "page": 1},
    id="doc-001",
)
```

### BaseDocumentTransformer

Transforms lists of documents (splitting, cleaning, filtering, etc.).

```python { .api }
class BaseDocumentTransformer(ABC):
    """Abstract base for document transformers.

    Implement transform_documents to process a list of documents.
    """

    def transform_documents(
        self,
        documents: Sequence[Document],
        **kwargs: Any,
    ) -> Sequence[Document]:
        """Transform a list of documents.

        Args:
            documents: Input documents.
            **kwargs: Implementation-specific options.

        Returns:
            Transformed documents.
        """

    async def atransform_documents(
        self,
        documents: Sequence[Document],
        **kwargs: Any,
    ) -> Sequence[Document]:
        """Async version of transform_documents."""
```

### BaseDocumentCompressor

Compresses/filters retrieved documents for relevance.

```python { .api }
class BaseDocumentCompressor(ABC):
    """Abstract base for compressing retrieved documents.

    Used in ContextualCompressionRetriever to post-process retriever results.
    """

    def compress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """Compress documents relative to the query.

        Args:
            documents: Documents to compress/filter.
            query: The user query for relevance assessment.
            callbacks: Optional callbacks.

        Returns:
            Compressed/filtered documents.
        """

    async def acompress_documents(
        self,
        documents: Sequence[Document],
        query: str,
        callbacks: Callbacks | None = None,
    ) -> Sequence[Document]:
        """Async compress_documents."""
```

### BaseRetriever

The abstract base for all retrievers.

```python { .api }
class BaseRetriever(RunnableSerializable[str, list[Document]], ABC):
    """Abstract base for document retrieval systems.

    Takes a string query and returns relevant documents.
    All Runnable methods (invoke, ainvoke, batch, etc.) are supported.

    Fields:
        tags: list[str] | None - Tags for tracing.
        metadata: dict | None - Metadata for tracing.
        verbose: bool = False
        callbacks: Callbacks = None
    """

    def invoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Retrieve documents for the given query."""

    async def ainvoke(
        self,
        input: str,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> list[Document]:
        """Async retrieve."""

    # Abstract methods to implement:
    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]: ...

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
    ) -> list[Document]: ...  # Defaults to run _get_relevant_documents in executor

# Type aliases
RetrieverInput = str
RetrieverOutput = list[Document]
RetrieverLike = Runnable[str, list[Document]]
RetrieverOutputLike = Runnable[Any, list[Document]]
```

```python
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document

class MyRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query: str, *, run_manager) -> list[Document]:
        # Simple keyword search
        return [d for d in self.docs if query.lower() in d.page_content.lower()]

retriever = MyRetriever(docs=[Document(page_content="Hello world")])
results = retriever.invoke("hello")
```

### Embeddings

Abstract interface for text embedding models.

```python { .api }
class Embeddings(ABC):
    """Abstract base for text embedding models.

    Embed documents for storage and queries for retrieval.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts for storage.

        Args:
            texts: List of strings to embed.

        Returns:
            List of embedding vectors (each a list of floats).
        """

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string for retrieval.

        Args:
            text: Query string.

        Returns:
            Embedding vector.
        """

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        """Async embed_documents."""

    async def aembed_query(self, text: str) -> list[float]:
        """Async embed_query."""


class FakeEmbeddings(Embeddings):
    """Fake embeddings for testing.

    Generates random vectors of the specified size.

    Args:
        size: int - Dimensionality of embedding vectors.
    """
    size: int


class DeterministicFakeEmbedding(FakeEmbeddings):
    """Deterministic fake embeddings (hash-based, consistent across calls).

    Suitable for tests requiring reproducibility.
    """
```

### VectorStore

Abstract base for vector stores that support semantic similarity search.

```python { .api }
class VectorStore(ABC):
    """Abstract base for vector stores.

    Stores documents with their embeddings and supports similarity search.
    """

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Add texts (with embeddings) to the vector store.

        Args:
            texts: Texts to add.
            metadatas: Optional metadata for each text.
            ids: Optional IDs for each text.

        Returns:
            List of IDs for the added texts.
        """

    async def aadd_texts(self, texts: Iterable[str], metadatas: list[dict] | None = None, ...) -> list[str]:
        """Async add_texts."""

    def add_documents(
        self,
        documents: list[Document],
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        """Add Document objects to the vector store.

        Args:
            documents: Documents to add. Uses page_content as text, metadata as metadata.
            ids: Optional IDs (uses doc.id if set, otherwise auto-generates).
        """

    async def aadd_documents(self, documents: list[Document], ...) -> list[str]:
        """Async add_documents."""

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        """Delete documents by IDs."""

    async def adelete(self, ids: list[str] | None = None, **kwargs: Any) -> bool | None:
        """Async delete."""

    def get_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        """Retrieve documents by their IDs."""

    async def aget_by_ids(self, ids: Sequence[str], /) -> list[Document]:
        """Async get_by_ids."""

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        """Return top-k most similar documents to query string.

        Args:
            query: Query string (will be embedded internally).
            k: Number of documents to return.
        """

    async def asimilarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Document]:
        """Async similarity_search."""

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        """Return top-k documents with similarity scores.

        Returns:
            List of (Document, score) tuples. Higher score = more similar.
        """

    async def asimilarity_search_with_score(self, query: str, k: int = 4, **kwargs) -> list[tuple[Document, float]]: ...

    def similarity_search_by_vector(
        self,
        embedding: list[float],
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        """Return top-k documents most similar to an embedding vector.

        Args:
            embedding: Query embedding vector.
            k: Number of documents to return.
        """

    async def asimilarity_search_by_vector(self, embedding: list[float], k: int = 4, **kwargs) -> list[Document]: ...

    def max_marginal_relevance_search(
        self,
        query: str,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        **kwargs: Any,
    ) -> list[Document]:
        """Return documents using Maximal Marginal Relevance.

        Balances relevance and diversity.

        Args:
            query: Query string.
            k: Number of documents to return.
            fetch_k: Number of documents to fetch before applying MMR.
            lambda_mult: Balance between relevance (1.0) and diversity (0.0).
        """

    async def amax_marginal_relevance_search(self, query: str, k: int = 4, fetch_k: int = 20, lambda_mult: float = 0.5, **kwargs) -> list[Document]: ...

    def search(
        self,
        query: str,
        search_type: str,
        **kwargs: Any,
    ) -> list[Document]:
        """Search by type: "similarity", "similarity_score_threshold", or "mmr"."""

    async def asearch(self, query: str, search_type: str, **kwargs: Any) -> list[Document]: ...

    def as_retriever(self, **kwargs: Any) -> VectorStoreRetriever:
        """Return a VectorStoreRetriever for this vector store.

        Args:
            search_type: "similarity", "similarity_score_threshold", or "mmr".
            search_kwargs: dict with search params (k, score_threshold, etc.)
        """

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        **kwargs: Any,
    ) -> VectorStore:
        """Create and populate a vector store from texts."""

    @classmethod
    async def afrom_texts(cls, texts: list[str], embedding: Embeddings, ...) -> VectorStore: ...

    @classmethod
    def from_documents(
        cls,
        documents: list[Document],
        embedding: Embeddings,
        **kwargs: Any,
    ) -> VectorStore:
        """Create and populate a vector store from documents."""

    @classmethod
    async def afrom_documents(cls, documents: list[Document], embedding: Embeddings, ...) -> VectorStore: ...


VST = TypeVar("VST", bound=VectorStore)  # TypeVar for VectorStore subclasses
```

### VectorStoreRetriever

A retriever backed by a vector store, created via `vectorstore.as_retriever()`.

```python { .api }
class VectorStoreRetriever(BaseRetriever):
    """Retriever backed by a vector store.

    Fields:
        vectorstore: VectorStore - The underlying vector store.
        search_type: Literal["similarity", "similarity_score_threshold", "mmr"] = "similarity"
        search_kwargs: dict - Keyword arguments for the search method.
            For "similarity": {"k": 4}
            For "similarity_score_threshold": {"k": 4, "score_threshold": 0.5}
            For "mmr": {"k": 4, "fetch_k": 20, "lambda_mult": 0.5}
        allowed_search_types: tuple - Allowed search_type values.
    """

    vectorstore: VectorStore
    search_type: str = "similarity"
    search_kwargs: dict = {"k": 4}

    def add_documents(self, documents: list[Document], **kwargs) -> list[str]:
        """Add documents to the underlying vector store."""
```

```python
# Create retriever from vector store
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.7, "k": 5},
)

# Use in a chain
docs = retriever.invoke("What is LangChain?")
```

### InMemoryVectorStore

```python { .api }
class InMemoryVectorStore(VectorStore):
    """In-memory vector store using numpy for similarity computation.

    Useful for testing and small datasets.

    Args:
        embedding: Embeddings - Embedding model to use.
    """

    def __init__(self, embedding: Embeddings) -> None: ...

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict] | None = None,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> InMemoryVectorStore: ...

    @classmethod
    def load(cls, path: str, embedding: Embeddings, **kwargs: Any) -> InMemoryVectorStore:
        """Load a vector store from a JSON file previously saved with dump()."""

    def dump(self, path: str) -> None:
        """Serialize and save the vector store to a JSON file."""
```

### Document Loaders

Base classes for loading documents from various sources.

```python { .api }
class BaseLoader(ABC):
    """Abstract base for document loaders.

    Implement lazy_load() to yield documents from a source.
    """

    def load(self) -> list[Document]:
        """Load all documents eagerly."""

    async def aload(self) -> list[Document]:
        """Async load all documents."""

    def lazy_load(self) -> Iterator[Document]:
        """Lazily yield documents. Override for efficient loading."""

    async def alazy_load(self) -> AsyncIterator[Document]:
        """Async lazy load."""

    def load_and_split(
        self,
        text_splitter: TextSplitter | None = None,
    ) -> list[Document]:
        """Load and split documents using a text splitter."""


class Blob(BaseModel):
    """Represents raw binary or text data with metadata.

    Fields:
        data: bytes | str | None - The blob data. None if path is set.
        mimetype: str | None - MIME type of the data.
        encoding: str = "utf-8" - Text encoding.
        path: str | Path | None - File path (if data is on disk).
        metadata: dict = {} - Additional metadata.
    """

    data: bytes | str | None = None
    mimetype: str | None = None
    encoding: str = "utf-8"
    path: str | None = None
    metadata: dict = {}

    def as_string(self) -> str:
        """Return blob contents as a string."""

    def as_bytes(self) -> bytes:
        """Return blob contents as bytes."""

    def as_bytes_io(self) -> BytesIO:
        """Return blob contents as a BytesIO object."""

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        *,
        encoding: str = "utf-8",
        mime_type: str | None = None,
        guess_type: bool = True,
        metadata: dict | None = None,
    ) -> Blob:
        """Create a Blob from a file path."""

    @classmethod
    def from_data(
        cls,
        data: str | bytes,
        *,
        encoding: str = "utf-8",
        mime_type: str | None = None,
        path: str | None = None,
    ) -> Blob:
        """Create a Blob from data."""


class BlobLoader(ABC):
    """Abstract base for loading blobs from a source."""

    def yield_blobs(self) -> Iterable[Blob]:
        """Yield Blob objects from the source."""


class BaseBlobParser(ABC):
    """Abstract base for parsing Blob objects into Documents."""

    def lazy_parse(self, blob: Blob) -> Iterator[Document]:
        """Parse a Blob into an iterator of Documents."""

    def parse(self, blob: Blob) -> list[Document]:
        """Parse a Blob into a list of Documents."""
```

### Example Selectors

Select few-shot examples based on similarity or length constraints.

```python { .api }
class BaseExampleSelector(ABC):
    """Abstract base for selecting few-shot examples."""

    def add_example(self, example: dict[str, str]) -> Any:
        """Add a new example to the selector."""

    async def aadd_example(self, example: dict[str, str]) -> Any:
        """Async add_example."""

    def select_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """Select examples based on the input variables.

        Args:
            input_variables: Current input variables.

        Returns:
            List of selected example dicts.
        """

    async def aselect_examples(self, input_variables: dict[str, str]) -> list[dict]:
        """Async select_examples."""


class LengthBasedExampleSelector(BaseExampleSelector):
    """Selects examples based on total token/word count.

    Fields:
        examples: list[dict] - All available examples.
        example_prompt: PromptTemplate - Template for formatting examples.
        max_length: int = 2048 - Max combined length.
        get_text_length: Callable[[str], int] - Function to measure text length.
    """

    examples: list[dict]
    example_prompt: PromptTemplate
    max_length: int = 2048
    get_text_length: Callable[[str], int] = len

    def add_example(self, example: dict) -> None: ...
    def select_examples(self, input_variables: dict) -> list[dict]: ...


class SemanticSimilarityExampleSelector(BaseExampleSelector):
    """Selects examples by embedding similarity to input.

    Fields:
        vectorstore: VectorStore - Store of embedded examples.
        k: int = 4 - Number of examples to select.
        example_keys: list[str] | None - Keys to include from example dicts.
        input_keys: list[str] | None - Input keys to compare against.
        vectorstore_kwargs: dict | None - Extra kwargs for similarity search.
    """

    vectorstore: VectorStore
    k: int = 4
    example_keys: list[str] | None = None
    input_keys: list[str] | None = None
    vectorstore_kwargs: dict | None = None

    @classmethod
    def from_examples(
        cls,
        examples: list[dict],
        embeddings: Embeddings,
        vectorstore_cls: type[VectorStore],
        k: int = 4,
        input_keys: list[str] | None = None,
        **kwargs: Any,
    ) -> SemanticSimilarityExampleSelector:
        """Create selector by embedding examples into a new vector store."""


class MaxMarginalRelevanceExampleSelector(SemanticSimilarityExampleSelector):
    """Selects examples using Max Marginal Relevance for diversity.

    Fields:
        fetch_k: int = 20 - Number of examples to fetch before applying MMR.
    """
    fetch_k: int = 20


def sorted_values(values: dict[str, str]) -> list[str]:
    """Sort a dict's values alphabetically and return as a list."""
```

### LangSmith Loader

```python { .api }
class LangSmithLoader(BaseLoader):
    """Load LangSmith Dataset examples as Document objects.

    Loads example inputs as page_content and places the full example in metadata.
    Useful for creating few-shot example retrievers from LangSmith datasets.

    Args:
        dataset_id: uuid.UUID | str | None - Dataset ID to load from.
        dataset_name: str | None - Dataset name (alternative to dataset_id).
        example_ids: Sequence[uuid.UUID | str] | None - Specific example IDs to load.
        as_of: datetime | str | None - Load examples as of a specific date.
        splits: Sequence[str] | None - Specific dataset splits to load.
        inline_s3_urls: bool = True - Inline S3 URLs into content.
        offset: int = 0 - Starting offset.
        limit: int | None - Maximum examples to load.
    """
```

```python
from langchain_core.document_loaders import LangSmithLoader

loader = LangSmithLoader(dataset_name="my-dataset", limit=100)
docs = list(loader.lazy_load())
# Each doc: Document(page_content=<input text>, metadata={"inputs": {...}, "outputs": {...}})
```

```python { .api }
PathLike = Union[str, Path]  # Type alias for file system paths used in Blob.from_path()
```

### Cross Encoders

```python { .api }
class BaseCrossEncoder(ABC):
    """Abstract base for cross-encoder reranking models.

    Cross-encoders score query-document pairs together for more accurate reranking.
    """

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        """Score query-document pairs.

        Args:
            text_pairs: List of (query, document) text pairs.

        Returns:
            List of relevance scores (higher = more relevant).
        """
```

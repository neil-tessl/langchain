# Indexing, Stores & Caches

Utilities for document indexing with deduplication, key-value storage, and LLM response caching.

## Capabilities

### Document Indexing

The indexing API efficiently indexes documents into a vector store while avoiding duplicates and handling deletions.

```python { .api }
def index(
    docs_source: BaseLoader | Iterable[Document],
    record_manager: RecordManager,
    vector_store: VectorStore,
    *,
    batch_size: int = 100,
    cleanup: Literal["incremental", "full"] | None = None,
    source_id_key: str | Callable[[Document], str] | None = None,
    force_update: bool = False,
    upsert_kwargs: dict[str, Any] | None = None,
) -> IndexingResult:
    """Index documents into a vector store with deduplication.

    Computes document hashes to skip unchanged documents, update changed ones,
    and optionally delete removed ones.

    Args:
        docs_source: Source of documents (loader or iterable).
        record_manager: Tracks which documents have been indexed.
        vector_store: Target vector store.
        batch_size: Number of documents per batch.
        cleanup: Deletion strategy:
            None - No deletion of old documents.
            "incremental" - Delete stale documents for sources that appear in current run.
            "full" - Delete all documents not in current run.
        source_id_key: Key in document metadata to use as source identifier,
                        or callable that extracts source ID from a Document.
                        Required when cleanup="incremental".
        force_update: Re-index even if document hash is unchanged.
        upsert_kwargs: Extra kwargs passed to vector_store.add_documents().

    Returns:
        IndexingResult with counts of added, updated, skipped, deleted documents.
    """

async def aindex(
    docs_source: BaseLoader | AsyncIterator[Document] | Iterable[Document],
    record_manager: RecordManager,
    vector_store: VectorStore,
    *,
    batch_size: int = 100,
    cleanup: Literal["incremental", "full"] | None = None,
    source_id_key: str | Callable[[Document], str] | None = None,
    force_update: bool = False,
    upsert_kwargs: dict[str, Any] | None = None,
) -> IndexingResult:
    """Async version of index()."""


class IndexingResult(TypedDict):
    """Result from an index() operation."""
    num_added: int     # New documents added.
    num_updated: int   # Existing documents updated (content changed).
    num_skipped: int   # Documents skipped (content unchanged).
    num_deleted: int   # Documents deleted (cleanup mode only).
```

```python
from langchain_core.indexing import index, aindex, InMemoryRecordManager
from langchain_core.documents import Document

# Set up record manager and vector store
record_manager = InMemoryRecordManager(namespace="my-index")
record_manager.create_schema()

# Index documents (first run: all added)
docs = [Document(page_content="Hello", metadata={"source": "doc1"})]
result = index(docs, record_manager, vector_store, cleanup="incremental", source_id_key="source")
# {"num_added": 1, "num_updated": 0, "num_skipped": 0, "num_deleted": 0}

# Second run with same docs (skipped - no change)
result = index(docs, record_manager, vector_store, cleanup="incremental", source_id_key="source")
# {"num_added": 0, "num_updated": 0, "num_skipped": 1, "num_deleted": 0}
```

### RecordManager

Abstract interface for tracking indexed documents.

```python { .api }
class RecordManager(ABC):
    """Tracks document indexing state for deduplication.

    Args:
        namespace: str - Namespace for isolating different indices.
    """

    namespace: str

    def create_schema(self) -> None:
        """Initialize the storage schema (e.g., create DB tables)."""

    async def acreate_schema(self) -> None:
        """Async create_schema."""

    def update(
        self,
        keys: Sequence[str],
        *,
        group_ids: Sequence[str | None] | None = None,
        time_at_least: float | None = None,
    ) -> None:
        """Update records for the given keys with current timestamp.

        Args:
            keys: Document hash keys to update.
            group_ids: Optional source IDs for each key.
            time_at_least: Minimum timestamp to set (useful for ordering).
        """

    async def aupdate(self, keys: Sequence[str], ...) -> None:
        """Async update."""

    def exists(self, keys: Sequence[str]) -> list[bool]:
        """Check which keys exist in the record manager.

        Returns:
            List of bools, True if corresponding key exists.
        """

    async def aexists(self, keys: Sequence[str]) -> list[bool]:
        """Async exists."""

    def list_keys(
        self,
        *,
        before: float | None = None,
        after: float | None = None,
        group_ids: Sequence[str] | None = None,
        limit: int | None = None,
    ) -> list[str]:
        """List all keys, optionally filtered by timestamp or group_id.

        Args:
            before: Only return keys updated before this timestamp.
            after: Only return keys updated after this timestamp.
            group_ids: Only return keys with these source IDs.
            limit: Max number of keys to return.
        """

    async def alist_keys(self, ...) -> list[str]:
        """Async list_keys."""

    def delete_keys(self, keys: Sequence[str]) -> None:
        """Delete records for the given keys."""

    async def adelete_keys(self, keys: Sequence[str]) -> None:
        """Async delete_keys."""


class InMemoryRecordManager(RecordManager):
    """In-memory implementation of RecordManager. Useful for testing."""
```

### DocumentIndex

A combined interface for a retriever that also supports upsert/delete operations.

```python { .api }
class DocumentIndex(BaseRetriever, ABC):
    """Abstract interface for a document store supporting retrieval + CRUD.

    Combines BaseRetriever with upsert/delete capabilities.
    """

    def upsert(
        self,
        items: Sequence[Document],
        /,
        **kwargs: Any,
    ) -> UpsertResponse:
        """Add or update documents by ID.

        Args:
            items: Documents to upsert.

        Returns:
            UpsertResponse with succeeded and failed ID lists.
        """

    async def aupsert(self, items: Sequence[Document], /, **kwargs: Any) -> UpsertResponse:
        """Async upsert."""

    def delete(
        self,
        ids: Sequence[str] | None = None,
        /,
        **kwargs: Any,
    ) -> DeleteResponse:
        """Delete documents by ID.

        Args:
            ids: IDs of documents to delete.
        """

    async def adelete(self, ids: Sequence[str] | None = None, /, **kwargs: Any) -> DeleteResponse:
        """Async delete."""

    def get(self, ids: Sequence[str], /, **kwargs: Any) -> list[Document]:
        """Retrieve documents by ID."""

    async def aget(self, ids: Sequence[str], /, **kwargs: Any) -> list[Document]:
        """Async get."""


class UpsertResponse(TypedDict):
    """Response from upsert operation."""
    succeeded: list[str]  # IDs that were successfully upserted.
    failed: list[str]     # IDs that failed to upsert.


class DeleteResponse(TypedDict, total=False):
    """Response from delete operation."""
    succeeded: list[str]  # IDs that were successfully deleted.
    failed: list[str]     # IDs that failed to delete.
    num_deleted: int       # Total number deleted.
```

### Key-Value Stores

Generic key-value storage interface.

```python { .api }
class BaseStore(ABC, Generic[K, V]):
    """Abstract key-value store interface.

    All operations work on batches of keys/values for efficiency.
    """

    def mget(self, keys: Sequence[K]) -> list[V | None]:
        """Get multiple values by keys.

        Args:
            keys: Keys to retrieve.

        Returns:
            List of values (None for missing keys).
        """

    async def amget(self, keys: Sequence[K]) -> list[V | None]:
        """Async mget."""

    def mset(self, key_value_pairs: Sequence[tuple[K, V]]) -> None:
        """Set multiple key-value pairs.

        Args:
            key_value_pairs: Sequence of (key, value) tuples.
        """

    async def amset(self, key_value_pairs: Sequence[tuple[K, V]]) -> None:
        """Async mset."""

    def mdelete(self, keys: Sequence[K]) -> None:
        """Delete multiple keys.

        Args:
            keys: Keys to delete.
        """

    async def amdelete(self, keys: Sequence[K]) -> None:
        """Async mdelete."""

    def yield_keys(
        self,
        *,
        prefix: str | None = None,
    ) -> Iterator[K] | Iterator[str]:
        """Iterate over keys, optionally filtered by prefix.

        Args:
            prefix: Only yield keys with this prefix.
        """

    async def ayield_keys(
        self,
        *,
        prefix: str | None = None,
    ) -> AsyncIterator[K] | AsyncIterator[str]:
        """Async yield_keys."""
```

### LLM Caching

Cache LLM responses to save API calls and speed up repeated queries.

```python { .api }
class BaseCache(ABC):
    """Abstract LLM response cache.

    Cache key is derived from (prompt, llm_string) where llm_string
    encodes the model configuration.
    """

    def lookup(
        self,
        prompt: str,
        llm_string: str,
    ) -> Sequence[Generation] | None:
        """Look up a cached response.

        Args:
            prompt: The prompt string (or serialized chat messages).
            llm_string: Serialized LLM configuration identifier.

        Returns:
            Cached generations if found, None on miss.
        """

    async def alookup(self, prompt: str, llm_string: str) -> Sequence[Generation] | None:
        """Async lookup."""

    def update(
        self,
        prompt: str,
        llm_string: str,
        return_val: Sequence[Generation],
    ) -> None:
        """Store a response in the cache.

        Args:
            prompt: The prompt string.
            llm_string: Serialized LLM configuration identifier.
            return_val: The generations to cache.
        """

    async def aupdate(self, prompt: str, llm_string: str, return_val: Sequence[Generation]) -> None:
        """Async update."""

    def clear(self, **kwargs: Any) -> None:
        """Clear all cached entries."""

    async def aclear(self, **kwargs: Any) -> None:
        """Async clear."""
```

```python
# Enable global LLM caching
from langchain_core.globals import set_llm_cache

# Using an in-memory cache from langchain_community:
# from langchain_community.cache import InMemoryCache
# set_llm_cache(InMemoryCache())

# Or implement your own:
class MyCache(BaseCache):
    def __init__(self):
        self._store = {}

    def lookup(self, prompt, llm_string):
        return self._store.get((prompt, llm_string))

    def update(self, prompt, llm_string, return_val):
        self._store[(prompt, llm_string)] = return_val

    def clear(self, **kwargs):
        self._store.clear()

set_llm_cache(MyCache())
# Now all LLM calls automatically check/update cache
```

### Chat History

```python { .api }
class BaseChatMessageHistory(ABC):
    """Abstract base for persistent chat message history.

    Used by RunnableWithMessageHistory to load/save messages per session.
    """

    @property
    def messages(self) -> list[BaseMessage]:
        """Return all messages in history."""

    async def aget_messages(self) -> list[BaseMessage]:
        """Async get messages."""

    def add_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Add multiple messages to history (preferred over add_message).

        Args:
            messages: Messages to add.
        """

    async def aadd_messages(self, messages: Sequence[BaseMessage]) -> None:
        """Async add_messages."""

    def add_message(self, message: BaseMessage) -> None:
        """Add a single message. Default: calls add_messages([message])."""

    async def aadd_message(self, message: BaseMessage) -> None:
        """Async add_message."""

    def add_user_message(self, message: str | BaseMessage) -> None:
        """Add a human message (convenience method)."""

    def add_ai_message(self, message: str | BaseMessage) -> None:
        """Add an AI message (convenience method)."""

    def clear(self) -> None:
        """Clear all messages from history."""

    async def aclear(self) -> None:
        """Async clear."""
```

### Rate Limiting

```python { .api }
class BaseRateLimiter(ABC):
    """Abstract rate limiter for controlling API call frequency."""

    def acquire(self, *, blocking: bool = True) -> bool:
        """Acquire permission to make an API call.

        Args:
            blocking: If True, block until tokens are available.
                      If False, return immediately with True/False.

        Returns:
            True if tokens acquired, False if not available (non-blocking only).
        """

    async def aacquire(self, *, blocking: bool = True) -> bool:
        """Async acquire."""


class InMemoryRateLimiter(BaseRateLimiter):
    """Token-bucket rate limiter implementation.

    Uses a sliding window token bucket algorithm.

    Args:
        requests_per_second: float = 1 - Maximum requests per second.
        check_every_n_seconds: float = 0.1 - Polling interval when blocking.
        max_bucket_size: float = 10 - Maximum tokens that can accumulate.
    """

    def __init__(
        self,
        *,
        requests_per_second: float = 1,
        check_every_n_seconds: float = 0.1,
        max_bucket_size: float = 10,
    ) -> None: ...
```

```python
from langchain_core.rate_limiters import InMemoryRateLimiter

# Limit to 2 requests per second
rate_limiter = InMemoryRateLimiter(
    requests_per_second=2,
    check_every_n_seconds=0.1,
    max_bucket_size=5,  # Allow bursts up to 5 requests
)

# Pass to a chat model:
model = SomeChatModel(rate_limiter=rate_limiter)
```

# Prompts

Prompt templates build inputs to language models from variables. All templates are `Runnable`, accepting a dict of variables and returning a `PromptValue`.

## Capabilities

### Base Prompt Template

```python { .api }
class BasePromptTemplate(RunnableSerializable[dict, PromptValue], ABC):
    """Abstract base for all prompt templates.

    Fields:
        input_variables: list[str] - Required input variable names.
        optional_variables: list[str] - Optional input variable names.
        input_types: dict[str, Any] - Expected types for input variables.
        partial_variables: dict[str, str | Callable] - Pre-filled variables.
        output_parser: BaseOutputParser | None - Optional parser for output.
        metadata: dict | None - Metadata for tracing.
        tags: list[str] | None - Tags for tracing.
    """

    input_variables: list[str]
    optional_variables: list[str]
    input_types: dict[str, Any]
    partial_variables: dict[str, str | Callable[[], str]]
    output_parser: BaseOutputParser | None
    metadata: dict | None
    tags: list[str] | None

    def format_prompt(self, **kwargs: Any) -> PromptValue:
        """Format template and return a PromptValue."""

    async def aformat_prompt(self, **kwargs: Any) -> PromptValue:
        """Async format_prompt."""

    def format(self, **kwargs: Any) -> str:
        """Format template and return a string. Implemented by subclasses."""

    async def aformat(self, **kwargs: Any) -> str:
        """Async format."""

    def partial(self, **kwargs: str | Callable[[], str]) -> BasePromptTemplate:
        """Return a new template with some variables pre-filled.

        Args:
            **kwargs: Variable names and their pre-filled values or callables.
        """

    def invoke(self, input: dict, config: RunnableConfig | None = None) -> PromptValue:
        """Invoke template with variable dict, return PromptValue."""

    async def ainvoke(self, input: dict, config: RunnableConfig | None = None) -> PromptValue: ...

    def save(self, file_path: str) -> None:
        """Save template to a file (JSON or YAML)."""
```

### PromptTemplate

Standard string prompt template.

```python { .api }
class PromptTemplate(StringPromptTemplate):
    """Template for string prompts with variable substitution.

    Supports f-string (default), jinja2, and mustache formats.

    Fields:
        template: str - The template string.
        template_format: Literal["f-string", "jinja2", "mustache"] = "f-string"
        validate_template: bool = False - Whether to validate template on init.
    """

    template: str
    template_format: Literal["f-string", "jinja2", "mustache"] = "f-string"
    validate_template: bool = False

    @classmethod
    def from_template(
        cls,
        template: str,
        *,
        template_format: str = "f-string",
        partial_variables: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> PromptTemplate:
        """Create a PromptTemplate from a string template.

        Args:
            template: Template string (variables in {braces} for f-string).
            template_format: "f-string", "jinja2", or "mustache".
            partial_variables: Optional pre-filled variables.
        """

    @classmethod
    def from_file(
        cls,
        template_file: str | Path,
        input_variables: list[str],
        **kwargs: Any,
    ) -> PromptTemplate:
        """Load a PromptTemplate from a file."""

    def format(self, **kwargs: Any) -> str:
        """Format template string with provided variables."""
```

```python
from langchain_core.prompts import PromptTemplate

# Basic f-string template
pt = PromptTemplate.from_template("Tell me a {adjective} joke about {topic}.")
result = pt.format(adjective="funny", topic="programming")
# or via invoke (returns PromptValue):
pv = pt.invoke({"adjective": "funny", "topic": "programming"})

# Jinja2 template
jinja_pt = PromptTemplate(
    template="Hello {{ name }}!",
    input_variables=["name"],
    template_format="jinja2",
)
```

### ChatPromptTemplate

Template for building lists of messages for chat models.

```python { .api }
class ChatPromptTemplate(BaseChatPromptTemplate):
    """Template that produces a list of chat messages.

    Messages can be specified as:
    - Tuples: ("role", "template string") where role is "human"/"ai"/"system"/"tool"
    - BaseMessage instances
    - Message prompt templates (HumanMessagePromptTemplate, etc.)
    - MessagesPlaceholder for variable message lists
    """

    messages: list[BaseMessagePromptTemplate | BaseMessage]

    @classmethod
    def from_messages(
        cls,
        messages: Sequence[
            MessageLikeRepresentation
            | BaseMessagePromptTemplate
            | tuple[str, str | list]
        ],
    ) -> ChatPromptTemplate:
        """Create from a list of message specifications.

        Args:
            messages: Each element can be:
                - A tuple ("role", "template") for message templates
                - A BaseMessage instance
                - A BaseMessagePromptTemplate instance
                - A MessagesPlaceholder instance
        """

    @classmethod
    def from_template(cls, template: str, **kwargs: Any) -> ChatPromptTemplate:
        """Create a single-message human template."""

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """Format and return the list of messages."""

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """Async format_messages."""

    def format(self, **kwargs: Any) -> str:
        """Format as a single string (join all messages)."""
```

```python
from langchain_core.prompts import ChatPromptTemplate

# From message tuples
template = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant speaking {language}."),
    ("human", "{question}"),
])
messages = template.format_messages(language="English", question="What is 2+2?")

# With MessagesPlaceholder for variable history
from langchain_core.prompts import MessagesPlaceholder

template_with_history = ChatPromptTemplate.from_messages([
    ("system", "You are helpful."),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{question}"),
])
# Invoke with actual messages in history:
messages = template_with_history.invoke({
    "history": [HumanMessage(content="Hi"), AIMessage(content="Hello!")],
    "question": "Remember what I said?",
})
```

### MessagesPlaceholder

Placeholder for inserting a list of messages.

```python { .api }
class MessagesPlaceholder(BaseMessagePromptTemplate):
    """Placeholder for inserting a list of messages into a chat template.

    Fields:
        variable_name: str - Name of the input variable holding the message list.
        optional: bool = False - If True, variable can be absent (uses empty list).
        n_messages: int | None = None - If set, only include the last n messages.
    """

    variable_name: str
    optional: bool = False
    n_messages: int | None = None
```

### Message Prompt Templates

```python { .api }
class HumanMessagePromptTemplate(BaseMessagePromptTemplate):
    """Template that generates a HumanMessage.

    Fields:
        prompt: StringPromptTemplate - The template for message content.
    """

    prompt: StringPromptTemplate

    @classmethod
    def from_template(cls, template: str, **kwargs: Any) -> HumanMessagePromptTemplate: ...


class AIMessagePromptTemplate(BaseMessagePromptTemplate):
    """Template that generates an AIMessage."""
    prompt: StringPromptTemplate

    @classmethod
    def from_template(cls, template: str, **kwargs: Any) -> AIMessagePromptTemplate: ...


class SystemMessagePromptTemplate(BaseMessagePromptTemplate):
    """Template that generates a SystemMessage."""
    prompt: StringPromptTemplate

    @classmethod
    def from_template(cls, template: str, **kwargs: Any) -> SystemMessagePromptTemplate: ...


class ChatMessagePromptTemplate(BaseMessagePromptTemplate):
    """Template that generates a ChatMessage with explicit role."""
    role: str
    prompt: StringPromptTemplate

    @classmethod
    def from_template(cls, template: str, role: str, **kwargs: Any) -> ChatMessagePromptTemplate: ...
```

### Base Chat Prompt Template

```python { .api }
class BaseChatPromptTemplate(BasePromptTemplate, ABC):
    """Abstract base for chat prompt templates."""

    def format_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """Format and return list of messages."""

    async def aformat_messages(self, **kwargs: Any) -> list[BaseMessage]:
        """Async version."""

    def format(self, **kwargs: Any) -> str:
        """Format as a single string (for non-chat usage)."""
```

### Few-Shot Prompt Templates

```python { .api }
class FewShotPromptTemplate(StringPromptTemplate):
    """String prompt template with few-shot examples.

    Fields:
        examples: list[dict] | None - Example dicts (used if no example_selector).
        example_selector: BaseExampleSelector | None - Selector to choose examples.
        example_prompt: PromptTemplate - Template for formatting individual examples.
        suffix: str - Template suffix appended after examples.
        prefix: str = "" - Template prefix prepended before examples.
        example_separator: str = "\\n\\n" - Separator between examples.
        input_variables: list[str] - Variables used in suffix/prefix.
        template_format: str = "f-string"
    """

    examples: list[dict] | None = None
    example_selector: BaseExampleSelector | None = None
    example_prompt: PromptTemplate
    suffix: str
    prefix: str = ""
    example_separator: str = "\n\n"
    template_format: str = "f-string"

    def format(self, **kwargs: Any) -> str:
        """Format with examples selected by example_selector or all examples."""


class FewShotChatMessagePromptTemplate(BaseChatPromptTemplate):
    """Chat prompt template with few-shot examples.

    Fields:
        examples: list[dict] | None - Example dicts.
        example_selector: BaseExampleSelector | None - Example selector.
        example_prompt: ChatPromptTemplate - Template for formatting examples.
        input_variables: list[str]
    """

    examples: list[dict] | None = None
    example_selector: BaseExampleSelector | None = None
    example_prompt: ChatPromptTemplate


class FewShotPromptWithTemplates(StringPromptTemplate):
    """Few-shot prompt using PromptTemplate objects (not just strings) for examples.

    Fields:
        examples: list[dict] | None
        example_selector: BaseExampleSelector | None
        example_prompt: StringPromptTemplate
        suffix: StringPromptTemplate | str
        prefix: StringPromptTemplate | str = ""
        example_separator: str = "\\n\\n"
    """
```

### DictPromptTemplate

```python { .api }
class DictPromptTemplate(BasePromptTemplate):
    """Prompt template that produces a dict output instead of a string."""
    template: dict[str, Any]
```

### Document Formatting

```python { .api }
def format_document(doc: Document, prompt: BasePromptTemplate[str]) -> str:
    """Format a Document using a prompt template.

    Args:
        doc: Document to format. Available variables: page_content, metadata keys.
        prompt: Template to use. Receives doc fields as variables.

    Returns:
        Formatted string.
    """

async def aformat_document(doc: Document, prompt: BasePromptTemplate[str]) -> str:
    """Async version of format_document."""

def load_prompt(path: str) -> BasePromptTemplate:
    """Load a prompt template from a file or URL (JSON or YAML format)."""
```

### String Template Utilities

```python { .api }
def check_valid_template(
    template: str,
    template_format: str,
    input_variables: list[str],
) -> None:
    """Validate a template string. Raises ValueError if invalid."""

def get_template_variables(
    template: str,
    template_format: str,
) -> list[str]:
    """Extract variable names from a template string.

    Args:
        template: The template string.
        template_format: "f-string", "jinja2", or "mustache".

    Returns:
        List of variable names found in the template.
    """

def jinja2_formatter(template: str, /, **kwargs: Any) -> str:
    """Format a string using Jinja2 template engine."""

def validate_jinja2(template: str, input_variables: list[str]) -> None:
    """Validate a Jinja2 template has exactly the given variables."""
```

### Prompt Values

Returned by `format_prompt()` and `invoke()` on prompt templates. Can be passed directly to language models.

```python { .api }
class PromptValue(Serializable, ABC):
    """Base class for prompt inputs to language models.

    Can be converted to both string and message formats.
    """

    def to_string(self) -> str:
        """Return prompt as a plain string (for use with LLMs)."""

    def to_messages(self) -> list[BaseMessage]:
        """Return prompt as a list of messages (for chat models)."""


class StringPromptValue(PromptValue):
    """String-based prompt value (produced by PromptTemplate).

    Fields:
        text: str - The formatted prompt string.
    """
    text: str

    def to_string(self) -> str: ...
    def to_messages(self) -> list[BaseMessage]: ...  # Returns [HumanMessage(text)]


class ChatPromptValue(PromptValue):
    """Chat-based prompt value (produced by ChatPromptTemplate).

    Fields:
        messages: Sequence[BaseMessage] - The formatted messages.
    """
    messages: Sequence[BaseMessage]

    def to_string(self) -> str: ...  # Uses get_buffer_string
    def to_messages(self) -> list[BaseMessage]: ...
```

### String Prompt Template Base

```python { .api }
class StringPromptTemplate(BasePromptTemplate, ABC):
    """Abstract base for prompt templates that output strings."""

    def format(self, **kwargs: Any) -> str:
        """Format template string with variables."""
```

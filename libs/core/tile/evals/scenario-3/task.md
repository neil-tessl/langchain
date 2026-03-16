# Chat Conversation Builder

Implement a function `build_conversation(turns: list[dict]) -> list` that converts a list of turn dictionaries into proper typed chat message objects.

Each turn dictionary has:
- `"role"`: one of `"system"`, `"human"`, or `"assistant"`
- `"content"`: the message text string

The function must return a list of typed message objects:
- `"system"` → a system message object
- `"human"` → a human message object
- `"assistant"` → an AI message object

Additionally, implement a function `make_tool_result(call_id: str, content: str) -> object` that creates a tool result message with the given tool call ID and content.

All message objects must be the proper typed classes from the package (not plain dicts or generic objects). Each returned object must have a `.content` attribute containing the message text.

## Capabilities

### Message type construction

- A turn `{"role": "system", "content": "Be helpful."}` produces a system message with `.content == "Be helpful."` [@test](./tests/test_messages.py)
- A turn `{"role": "human", "content": "Hello!"}` produces a human message with `.content == "Hello!"` [@test](./tests/test_messages.py)
- A turn `{"role": "assistant", "content": "Hi there!"}` produces an AI message with `.content == "Hi there!"` [@test](./tests/test_messages.py)
- `make_tool_result("call_123", "42")` returns a tool message with `.content == "42"` and `.tool_call_id == "call_123"` [@test](./tests/test_messages.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing typed chat message classes for constructing and manipulating conversations.

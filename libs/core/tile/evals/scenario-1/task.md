# Customer Support Chat Prompt Builder

Build a function `build_support_prompt(product: str, issue: str, history: list) -> list` that constructs a list of formatted chat messages for a customer support assistant.

The function must use a chat prompt template with the following structure:
1. A **system message** that sets the assistant's role: `"You are a helpful support assistant for {product}."`
2. A **messages placeholder** for inserting conversation history (variable name: `"history"`)
3. A **human message** asking about the issue: `"I have a problem: {issue}"`

The function should format the template with the provided `product`, `issue`, and `history` values, and return the resulting list of message objects.

Each message in the returned list must be a proper message object with a `.content` attribute.

## Capabilities

### Chat prompt template construction

- With `product="Acme Widget"`, `issue="it won't turn on"`, `history=[]`, the result is a list of 2 messages: a system message with content `"You are a helpful support assistant for Acme Widget."` and a human message with content `"I have a problem: it won't turn on"` [@test](./tests/test_prompt.py)
- With `history` containing one `HumanMessage("Hello")` and one `AIMessage("Hi!")`, the result contains 4 messages in order: system, human history, AI history, human issue [@test](./tests/test_prompt.py)
- The system message has the correct role indicator (role/type of `"system"`) [@test](./tests/test_prompt.py)
- The final human message has the correct role indicator (role/type of `"human"`) [@test](./tests/test_prompt.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing chat prompt templates, message types, and the Runnable interface.

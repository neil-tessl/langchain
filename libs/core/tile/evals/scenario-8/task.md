# Stateful Echo Bot with Memory

Build a stateful echo chain that remembers conversation history across invocations.

Implement a function `make_echo_chain() -> tuple[object, dict]` that returns:
1. A stateful runnable chain
2. An in-memory store (a plain Python dict) where session histories are stored

The chain must:
- Accept a list of messages as input (the new user messages for this turn)
- Echo back a summary: `"You said N message(s). History has M total message(s)."` where N is the count of new input messages and M is the total number of messages in the session history after saving
- Use the package's message history wrapper to automatically load and save history per session
- Use a session identifier `"session_id"` as the configurable key for selecting history

The in-memory history must be stored in the returned dict, keyed by session_id, as `BaseChatMessageHistory` instances.

Invocations use `config={"configurable": {"session_id": "<id>"}}`.

## Capabilities

### Conversation memory management

- First invocation with `session_id="s1"` and input `[HumanMessage("hi")]` returns a string containing `"1 message(s)"` and `"1 total"` (or similar counts) [@test](./tests/test_memory.py)
- Second invocation with same `session_id="s1"` and input `[HumanMessage("hello")]` returns a string indicating 2 total messages in history [@test](./tests/test_memory.py)
- Invocation with a different `session_id="s2"` starts fresh (history count reflects only s2's messages) [@test](./tests/test_memory.py)
- The in-memory store contains history entries for each session that was used [@test](./tests/test_memory.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing conversation history management primitives including `RunnableWithMessageHistory` and `BaseChatMessageHistory`.

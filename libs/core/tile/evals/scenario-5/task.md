# Content Type Router

Build a function `make_content_router() -> object` that returns a runnable that routes a dict input `{"type": str, "content": str}` to one of three processing branches based on the `"type"` key:

- If `type == "code"`: return `"[CODE] " + content.strip()`
- If `type == "question"`: return `"[Q] " + content.strip() + "?"`
- Default (any other type): return `"[GENERAL] " + content.strip()`

The router must be built using the package's conditional branching primitive that evaluates conditions and dispatches to the matching branch. Each branch must be a distinct runnable step. The default case must be explicitly handled.

## Capabilities

### Conditional branch routing

- `router.invoke({"type": "code", "content": "print('hello')"})` returns `"[CODE] print('hello')"` [@test](./tests/test_router.py)
- `router.invoke({"type": "question", "content": "  What is AI  "})` returns `"[Q] What is AI?"` [@test](./tests/test_router.py)
- `router.invoke({"type": "news", "content": "Breaking story"})` returns `"[GENERAL] Breaking story"` (default branch) [@test](./tests/test_router.py)
- `router.invoke({"type": "question", "content": "How does it work"})` returns `"[Q] How does it work?"` [@test](./tests/test_router.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing conditional branching primitives for routing inputs to different processing paths.

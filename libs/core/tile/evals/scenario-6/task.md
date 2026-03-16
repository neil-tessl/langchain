# Resilient Number Parser

Build a function `make_resilient_parser() -> object` that returns a runnable which parses a string into an integer.

The runnable should:
1. **Primary step**: Try to parse the input string directly using `int(input)`. If this fails with a `ValueError`, fall through to the fallback.
2. **Fallback step**: Strip whitespace and any non-numeric characters from the string (keeping only digits), then parse using `int()`. If the result is an empty string, raise a `ValueError`.

The returned runnable must be constructed by attaching a fallback to the primary runnable using the package's fallback mechanism—not by wrapping everything in a try/except block inside a single function.

## Capabilities

### Fallback chain execution

- `parser.invoke("42")` returns `42` (primary succeeds) [@test](./tests/test_parser.py)
- `parser.invoke("  99  ")` returns `99` (primary fails on spaces, fallback succeeds by stripping) [@test](./tests/test_parser.py)
- `parser.invoke("$123.00")` returns `123` (primary fails, fallback strips non-digits to `"123"`) [@test](./tests/test_parser.py)
- `parser.invoke("abc")` raises a `ValueError` (both primary and fallback fail) [@test](./tests/test_parser.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing fallback primitives for building resilient chains that gracefully handle errors.

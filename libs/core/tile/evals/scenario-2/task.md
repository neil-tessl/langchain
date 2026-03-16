# LLM Output Parsing Utilities

Implement three output parsing functions that convert raw LLM text output into usable Python values.

### Function 1: `parse_to_string(text: str) -> str`

Parse raw LLM output into a clean Python string. Should strip any surrounding whitespace.

### Function 2: `parse_to_json(text: str) -> dict`

Parse raw LLM output that contains a JSON object. Should handle output that may have markdown code fences (e.g., ` ```json\n{...}\n``` `). Returns the parsed dictionary.

### Function 3: `parse_to_list(text: str) -> list[str]`

Parse raw LLM output that is a comma-separated list of values (e.g., `"apple, banana, cherry"`). Returns a Python list of stripped string items.

Each function must be implemented using the appropriate output parser class from the package—not with manual string manipulation or `json.loads()` directly.

## Capabilities

### Output parser usage

- `parse_to_string("  Hello World  ")` returns `"Hello World"` [@test](./tests/test_parsers.py)
- `parse_to_json('{"name": "Alice", "age": 30}')` returns `{"name": "Alice", "age": 30}` [@test](./tests/test_parsers.py)
- `parse_to_json("```json\n{\"key\": \"value\"}\n```")` returns `{"key": "value"}` [@test](./tests/test_parsers.py)
- `parse_to_list("apple, banana, cherry")` returns `["apple", "banana", "cherry"]` [@test](./tests/test_parsers.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, including output parser classes for converting LLM text output to structured Python objects.

# Multi-Metric Text Analyzer

Build a function `analyze_text(text: str) -> dict` that computes multiple metrics about a text string simultaneously using parallel execution.

The function must compute all of the following metrics **in parallel** (as a single parallel runnable unit), and return them as a dictionary:

- `"word_count"`: the number of words (split by whitespace)
- `"char_count"`: the number of characters (including spaces)
- `"uppercase"`: the text converted to uppercase
- `"reversed"`: the text reversed character by character

Each metric computation must be defined as a separate named step in a parallel runnable map. The parallel map must be constructed using the package's parallel execution primitive—not by calling each function individually and building the dict manually.

## Capabilities

### Parallel runnable map execution

- `analyze_text("hello world")` returns `{"word_count": 2, "char_count": 11, "uppercase": "HELLO WORLD", "reversed": "dlrow olleh"}` [@test](./tests/test_analyzer.py)
- `analyze_text("LangChain")` returns `{"word_count": 1, "char_count": 9, "uppercase": "LANGCHAIN", "reversed": "niahCgnaL"}` [@test](./tests/test_analyzer.py)
- The result is produced by a single `.invoke()` call on a parallel runnable, not by calling individual functions separately [@test](./tests/test_analyzer.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing parallel runnable primitives for concurrent execution of multiple processing steps.

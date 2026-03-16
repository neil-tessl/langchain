# Text Processing Pipeline

Build a sequential text processing pipeline that performs three transformations on an input string in order:

1. Strip leading and trailing whitespace from the input string
2. Convert the stripped string to uppercase
3. Append the suffix `" [DONE]"` to the uppercased string

The pipeline must be constructed by composing three individual processing steps into a single runnable chain. Each step should be defined as a separate unit and connected together using the package's chain composition mechanism.

When invoked with a string input, the chain should return the fully transformed string.

## Capabilities

### Sequential chain composition

- Invoking the chain with `"  hello world  "` returns `"HELLO WORLD [DONE]"` [@test](./tests/test_pipeline.py)
- Invoking the chain with `"  langchain  "` returns `"LANGCHAIN [DONE]"` [@test](./tests/test_pipeline.py)
- Invoking the chain with `"already clean"` returns `"ALREADY CLEAN [DONE]"` [@test](./tests/test_pipeline.py)
- Each step in the chain is a distinct runnable unit (not a single combined function) [@test](./tests/test_pipeline.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, including the LangChain Expression Language (LCEL) and Runnable primitives.

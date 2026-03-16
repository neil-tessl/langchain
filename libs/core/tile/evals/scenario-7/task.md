# Agent Calculator Tools

Define two tools that an agent can use for arithmetic operations:

### Tool 1: `add_numbers`
- **Description**: `"Add two numbers together and return the sum."`
- **Input**: `a` (float) and `b` (float)
- **Output**: returns `a + b` as a float
- Must be defined using the `@tool` decorator

### Tool 2: `multiply_numbers`
- **Description**: `"Multiply two numbers and return the product."`
- **Input**: `a` (float) and `b` (float)
- **Output**: returns `a * b` as a float
- Must be defined using a structured tool factory from the package

Both tools must:
- Have a `.name` attribute matching the function/tool name
- Have a `.description` attribute matching the description above
- Have an `.args_schema` that is a Pydantic model with fields `a` and `b`
- Be invocable using `.invoke({"a": ..., "b": ...})`

## Capabilities

### Tool creation and definition

- `add_numbers.invoke({"a": 3.0, "b": 4.5})` returns `7.5` [@test](./tests/test_tools.py)
- `multiply_numbers.invoke({"a": 2.5, "b": 4.0})` returns `10.0` [@test](./tests/test_tools.py)
- `add_numbers.name == "add_numbers"` and `add_numbers.description == "Add two numbers together and return the sum."` [@test](./tests/test_tools.py)
- `add_numbers.args_schema` is a Pydantic model class with fields `a` and `b` [@test](./tests/test_tools.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing tool definition primitives including the `@tool` decorator and structured tool factories.

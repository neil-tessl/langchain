# Configurable Text Formatter

Build a configurable text formatting runnable using the following specification:

Implement a class `TextFormatter` that extends `RunnableSerializable` and has two configurable fields:

1. `prefix: str` — a string prepended to the output (default: `""`)
2. `suffix: str` — a string appended to the output (default: `""`)

When invoked with a string input, the runnable returns `prefix + input + suffix`.

The `prefix` and `suffix` fields must be declared as configurable using the package's `ConfigurableField` mechanism so that they can be overridden at runtime via `with_config()`.

Implement `make_formatter() -> object` that returns an instance of `TextFormatter` with default empty prefix and suffix.

## Capabilities

### Runtime configurable fields

- `make_formatter().invoke("hello")` returns `"hello"` (no prefix/suffix) [@test](./tests/test_formatter.py)
- `make_formatter().with_config(configurable={"prefix": ">>", "suffix": "<<"}).invoke("hello")` returns `">>hello<<"` [@test](./tests/test_formatter.py)
- `make_formatter().configurable_fields(prefix=ConfigurableField(id="prefix"), suffix=ConfigurableField(id="suffix"))` returns a configurable runnable (has a `config_specs` list with `prefix` and `suffix` entries) [@test](./tests/test_formatter.py)
- Two separately configured instances of the same formatter produce different outputs without interfering with each other [@test](./tests/test_formatter.py)

## Dependencies { .dependencies }

### langchain-core 1.2.19 { .dependency }

Core abstractions and building blocks for the LangChain ecosystem, providing `RunnableSerializable`, `ConfigurableField`, and the `with_config()` mechanism for runtime configuration of runnable fields.

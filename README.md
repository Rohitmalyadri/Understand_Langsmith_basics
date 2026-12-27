# LangSmith Tutorial

Small, runnable examples for tracing LLM calls, connecting tools to agents, creating
evaluation datasets, and measuring model output with LangSmith. The examples are
organized in [`main.py`](main.py); each can be selected from the command line.

## Requirements

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- An [OpenRouter API key](https://openrouter.ai/keys)
- A LangSmith API key for tracing and evaluation

Install the project dependencies:

```powershell
uv sync
```

Create a `.env` file in the project root:

```dotenv
OPENROUTER_API_KEY=your-openrouter-api-key
LANGSMITH_API_KEY=your-langsmith-api-key
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=langsmith-tutorial
```

Keep `.env` private; do not commit API keys. `LANGSMITH_PROJECT` is optional and
sets the project name used for traces.

## Examples

Run an example from the project root:

```powershell
uv run python main.py --example <name>
```

| Name | What it demonstrates |
| --- | --- |
| `tracing` | Trace a word-count tool and an OpenRouter chat request with LangSmith. |
| `local-tool` | Give a LangChain agent a Python function as a tool. |
| `mcp-tool` | Connect an agent to the local `mcp_server.py` tool over stdio. |
| `create-dataset` | Create the `sentiment_analysis` dataset and add its examples once. |
| `sentiment-evaluation` | Classify dataset entries and score predictions against reference labels. |

If `--example` is omitted, the script runs `sentiment-evaluation`:

```powershell
uv run python main.py
```

To run the sentiment evaluation for the first time, create its dataset first:

```powershell
uv run python main.py --example create-dataset
uv run python main.py --example sentiment-evaluation
```

The tracing example requires LangSmith tracing to be enabled. The dataset and
evaluation examples use the LangSmith API, and all examples that call a model use
the `OPENROUTER_API_KEY`.

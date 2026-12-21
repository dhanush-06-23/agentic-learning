# CLAUDE.md

## Overview

Personal learning repo for LangChain v1 and LangGraph. It is almost entirely Jupyter notebooks, with no application code, tests, or build/lint tooling to run. The only Python module is a placeholder, `src/agentic_learning/__init__.py`, which holds a "Hello" `main()` and is exposed as the `agentic-learning` script.

## Layout

- `updatedlangchain/` has numbered LangChain v1 notebooks, meant to be read in order:
  1. `1-langchainintro.ipynb`: `create_agent`, `init_chat_model`, and the Gemini, OpenAI and Groq integrations. Also streaming and `batch`.
  2. `2-tools.ipynb`: the `@tool` decorator, `bind_tools`, and a manual tool-execution loop.
  3. `3-messages.ipynb`: message types.
  4. `4-structuredoutput.ipynb`: `with_structured_output`, `response_format` on `create_agent`, and Pydantic, TypedDict and dataclass schemas.
  5. `5-middleware.ipynb`: `SummarizationMiddleware`, `HumanInTheLoopMiddleware`, and `InMemorySaver` checkpointing with `thread_id`.
- `langgraph/1-BasicChatbot/1-basicchatbot.ipynb`: LangGraph basics. It covers a `State` TypedDict with the `add_messages` reducer and a `StateGraph` with START, a node and END. It also covers `invoke` and `stream`, and has a Tavily search tool at the end.
- `src/agentic_learning/`: the placeholder package described above.

## Setup

- Python 3.12 (`.python-version`). Dependencies are managed with **uv** (`pyproject.toml` and `uv.lock`). `requirements.txt` is an unpinned mirror of the same packages.
- Install with `uv sync`. The `.venv/` is gitignored. Notebooks run on the venv through `ipykernel`.
- Key dependencies: `langchain`, `langgraph`, `langchain-openai`, `langchain-google-genai`, `langchain-groq`, `langchain-tavily`, `langchain-community`, `langsmith`, `python-dotenv`.
- API keys come from a gitignored `.env` file, loaded with `load_dotenv()`. The notebooks expect `OPENAI_API_KEY`, `GOOGLE_API_KEY` and `GROQ_API_KEY`. Tavily search also needs `TAVILY_API_KEY`. LangSmith keys are optional.

## Conventions and gotchas

- Each notebook starts with `load_dotenv()` and some copy the keys into `os.environ`. Keep that pattern, and never hardcode or commit keys.
- Notebooks use the LangChain v1 API (`langchain.agents.create_agent`, `langchain.chat_models.init_chat_model`, `langchain.agents.middleware`), not the legacy chains and `AgentExecutor`.
- Model name strings in the notebooks (for example `gpt-5.4`, `gemini-3.8-flash`, `qwen/qwen3.8-27b`) are the author's choices. Check them against the provider before assuming they are errors or are valid.
- Some cells are deliberately incomplete or broken, for example `agent.invoke()` with no arguments in notebook 1, and mixing `BaseModel` with `@dataclass` in notebook 4. Treat these as scratch learning cells, not bugs to fix, unless asked.
- When editing notebooks, edit with `NotebookEdit`. Don't hand-edit the JSON, and avoid committing large cell outputs.

# langchain-academy-learn

**LangChain Python Fundamentals · Completed hands-on learning project**

![Course completed](https://img.shields.io/badge/Course-Completed-2E7D32)
![Python 3.14+](https://img.shields.io/badge/Python-3.14%2B-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.6-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.3-1C3C3C)
![uv](https://img.shields.io/badge/Dependencies-uv-DE5FE9)

## Overview

A record of my completed LangChain Python course, progressing from model calls and tools to stateful agents, MCP integrations, specialist subagents, and middleware. The repository contains **17 learning scripts across three modules**, plus a minimal Python package entry point.

The practical projects bring these concepts together in a personal chef, a wedding planner, and a simulated email assistant. Each exercise is kept as a standalone Python script so its agent configuration and execution flow are easy to inspect.

> These are course exercises and learning projects. The `production-ready-agent/` directory covers production-oriented concepts; its name does not indicate that these examples are deployed or hardened production systems.

## Course and completion

| Item | Details |
| --- | --- |
| Course | [Introduction to LangChain — Python](https://academy.langchain.com/courses/foundation-introduction-to-langchain-python) |
| Provider | LangChain Academy |
| Status | **Completed** |
| Learning progression | Create Agent → Advanced Agent → Production-Ready Agent |
| Projects | Personal Chef · Wedding Planner · Email Assistant |
| Repository | [therealvishnuvinayan/langchain-python-fundamentals](https://github.com/therealvishnuvinayan/langchain-python-fundamentals) |
| Python project name | `langchain-academy-learn`, as declared in `pyproject.toml` |

The curriculum and exercise ideas are attributed to LangChain Academy. This repository documents my hands-on implementations and learning from the course. Completion describes course progress; the implementation notes below describe the current state of the checked-in code.

## Contents

- [Technologies](#technologies)
- [Concepts explored](#concepts-explored)
- [Learning modules and implementations](#learning-modules-and-implementations)
- [Project structure](#project-structure)
- [Installation and environment setup](#installation-and-environment-setup)
- [Running the exercises](#running-the-exercises)
- [Implementation boundaries](#implementation-boundaries)
- [Key learning outcomes](#key-learning-outcomes)
- [Author](#author)

## Technologies

Dependency declarations live in [pyproject.toml](pyproject.toml); exact resolved versions are recorded in [uv.lock](uv.lock). The table shows the project's Python/build requirements and locked library versions.

| Technology | Version / configuration | Use in this repository |
| --- | --- | --- |
| Python | `>=3.14`; `.python-version` selects `3.14` | Standalone scripts, dataclasses, type annotations, and asynchronous execution |
| uv / uv_build | `uv_build>=0.12.5,<0.13.0` | Environment management, dependency locking, and package builds |
| LangChain | `1.6.0` | `create_agent`, model initialization, messages, tools, structured responses, and middleware |
| LangGraph | `1.3.2` | In-memory checkpoints, runtime support, state updates, and interrupt/resume commands |
| OpenAI integration | `langchain-openai==1.8.8` | Scripts configure `openai:gpt-5.4-mini`; one exercise also selects `openai:gpt-5.4` |
| Pydantic | `2.14.4` | Typed structured output with `BaseModel` and `Field` |
| MCP | `mcp==1.30.0`, `langchain-mcp-adapters==0.3.2` | FastMCP server, tools, resources, prompts, stdio, and Streamable HTTP clients |
| Tavily | `tavily-python==0.8.5` | Web searches for weather, recipes, documentation, and venues |
| SQL utilities | `langchain-community==0.4.2`, `sqlalchemy==2.1.10`, Python `sqlite3` | Database schema inspection and queries against an external Chinook database |
| Supporting libraries | `python-dotenv==1.2.4`, `requests==2.34.2`, `rich==15.0.0` | Environment loading, fetching an MCP resource, and formatted terminal output |

LangGraph and Pydantic are imported directly by the exercises and installed through LangChain's dependencies. `langchain-anthropic` and `ipywidgets` are also declared dependencies, but the checked-in Python files do not use them; there are no notebooks in the repository.

## Concepts explored

| Area | Implemented learning focus |
| --- | --- |
| Models and messages | Model initialization, system prompts, few-shot examples, message objects, synchronous invocation, and asynchronous invocation |
| Structured and multimodal inputs/outputs | Pydantic response schemas and a text-plus-image message containing a Base64 PNG |
| Tools and integrations | Typed `@tool` functions, Tavily search, SQL queries, and MCP tools/resources/prompts |
| Memory and state | Thread-scoped `InMemorySaver`, runtime context dataclasses, custom `AgentState`, and `Command` updates with matching `ToolMessage` IDs |
| Multi-agent orchestration | A supervisor-style agent delegates to specialist agents exposed as tools |
| Context management | Summarization middleware and a `before_agent` hook that removes tool messages from an example history |
| Runtime adaptation | Dynamic prompts, role-based selection of model-visible tools, and model selection by message count |
| Human oversight and access control | Interrupt/resume decisions, simulated authentication, state-dependent tool availability, and approval before simulated email sending |

Memory is **short-term and in-process**. No long-term memory store or persistence across process restarts is implemented. Token streaming appears as a commented example in the foundational models script, rather than an active execution path.

## Learning modules and implementations

### Module 1 — Create Agent

The first module introduces the building blocks and combines them in an interactive personal chef.

| Exercise | Implementation and behavior |
| --- | --- |
| [foundational_models.py](create-agent/foundational_models.py) | Initializes a chat model and creates an agent with a fictional city prompt. `CapitalInfo` defines `name`, `location`, `vibe`, and `economy`; the active example prints the structured response's name. Direct model invocation, multi-message conversations, and token streaming remain commented examples. |
| [tools.py](create-agent/tools.py) | Defines square-root and weather-search tools and creates separate agents for each. The active invocation asks for San Francisco weather through Tavily; the square-root invocation is commented out. |
| [short-term-memory.py](create-agent/short-term-memory.py) | Runs an interactive conversation with `InMemorySaver` and a fixed `thread_id`, retaining messages for the lifetime of the process. |
| [multimodal-inputs.py](create-agent/multimodal-inputs.py) | Reads the included PNG, encodes it as Base64, and sends text plus an `image_url` content block to an OpenAI model configured with `use_responses_api=True`. Includes missing-file and invocation error handling. |
| [personal-chef-project.py](create-agent/personal-chef-project.py) | Combines an interactive chat loop, a Tavily `web_search` tool, a cooking/meal-planning prompt, and short-term conversation memory. Search exceptions are returned as tool error data. |

The bundled [image.png](create-agent/image.png) is the sample image for the multimodal exercise. Its relative path requires running that script from `create-agent/`.

### Module 2 — Advanced Agent

This module extends agents with external capabilities, runtime context, mutable state, and delegation.

| Exercise | Implementation and behavior |
| --- | --- |
| [mcp-server.py](advanced-agent/mcp/mcp-server.py) | Exposes a Tavily search tool, a resource that fetches the [LangChain MCP adapters README](https://github.com/langchain-ai/langchain-mcp-adapters/blob/main/README.md), and an assistant prompt using FastMCP over stdio. |
| [mcp-client.py](advanced-agent/mcp/mcp-client.py) | Launches the local server with the current Python interpreter, loads its tools/resource/prompt, and asynchronously asks an agent about `langchain-mcp-adapters` with the fetched documentation as context. |
| [context-and-state.py](advanced-agent/context-and-state.py) | Supplies default color preferences through `ColorContext`. Tools read runtime context and custom state; an update tool returns a `Command` that changes the favorite color and adds a tool response. Checkpoints retain updates within the conversation. |
| [multi-agent-system.py](advanced-agent/multi-agent-system.py) | Wraps two specialist agents as tools for a coordinating agent: one calculates square roots, the other squares. The active question asks for the square of `456`. |
| [wedding-planner.py](advanced-agent/wedding-planner.py) | Builds a coordinator with travel, venue, and playlist specialists. Collects origin, destination, guest count, and genre into `WeddingState`; delegates asynchronously; prints the combined response and current custom state. Requires a database that is not bundled. |

The wedding planner combines the module's concepts in this architecture:

```mermaid
flowchart TD
    User[Interactive user] --> Coordinator[Wedding coordinator]
    Coordinator --> Update[update_state tool]
    Update --> State[WeddingState and in-memory checkpoint]
    State -. runtime state .-> Coordinator
    Coordinator --> Flights[search_flights tool]
    Coordinator --> Venues[search_venues tool]
    Coordinator --> Playlist[suggest_playlist tool]
    Flights --> TravelAgent[Travel specialist]
    Venues --> VenueAgent[Venue specialist]
    Playlist --> PlaylistAgent[Playlist specialist]
    TravelAgent --> MCP[Kiwi MCP over Streamable HTTP]
    VenueAgent --> Tavily[Tavily web search]
    PlaylistAgent --> DB[Chinook SQLite database]
```

The travel specialist uses the configured endpoint `https://mcp.kiwi.com`. The playlist specialist inspects the database schema and queries through a SQLite connection opened in read-only mode. The coordinator's prompt directs it to save all required state before delegating, and to avoid reservations or purchases. These prompt instructions are distinct from programmatic enforcement.

### Module 3 — Production-Ready Agent

The final module explores middleware, conversation management, approval workflows, and dynamic behavior.

| Exercise | Implementation and behavior |
| --- | --- |
| [managing-long-conversations.py](production-ready-agent/managing-long-conversations.py) | Applies `SummarizationMiddleware` to a supplied fictional conversation, configured with a `100`-token trigger and retention of `1` recent message. Prints the resulting history and response. |
| [managing-long-conversations-using-before-agent.py](production-ready-agent/managing-long-conversations-using-before-agent.py) | Uses `@before_agent` and `RemoveMessage` to remove every `ToolMessage` from a supplied device-support conversation before model execution. This demonstrates selective deletion, rather than a general token-budget trimming algorithm. |
| [human-in-the-loop.py](production-ready-agent/human-in-the-loop.py) | Reads an email from custom state, interrupts a simulated send tool, and includes approve, reject, and edit `Command(resume=...)` examples. The script runs those examples sequentially; see the execution caveat below. |
| [dynamic-agents.py](production-ready-agent/dynamic-agents.py) | Uses `@dynamic_prompt` and a `LanguageContext` dataclass to choose a language-specific system prompt. The active invocation requests Irish. |
| [dynamic-agents-advanced.py](production-ready-agent/dynamic-agents-advanced.py) | Uses `@wrap_model_call` to expose web search and SQL to an `internal` role, while limiting other roles to web search. The active invocation uses the internal role to ask for the artist count. Requires Chinook. |
| [dynamic-agents-with-models.py](production-ready-agent/dynamic-agents-with-models.py) | Selects `openai:gpt-5.4` when the message count exceeds `10`, otherwise `openai:gpt-5.4-mini`. Runs interactively with in-memory checkpoints and reports the selected model. |
| [email-assistant.py](production-ready-agent/email-assistant.py) | Combines `EmailContext`, an `authenticated` state field, state-dependent prompts/tools, and tool-level authentication checks. Simulates inbox reading and email sending, with an interactive approve/reject loop for send requests. |

The email assistant's simulated access and approval flow is:

```mermaid
flowchart LR
    User[User] --> Auth[Authenticate against demo context]
    Auth --> State{Authenticated state?}
    State -->|No| Retry[Authentication tool available]
    Retry --> Auth
    State -->|Yes| Email[Inbox and send tools available]
    Email --> Inbox[Read simulated inbox]
    Email --> Review{Human reviews send request}
    Review -->|Approve| Send[Simulate sending email]
    Review -->|Reject| Reject[Return rejection to agent]
```

## Project structure

Source, configuration, and learning resources are shown below. Local environments, Git internals, and operating-system metadata are omitted.

```text
langchain-academy-learn/
├── create-agent/
│   ├── foundational_models.py
│   ├── tools.py
│   ├── short-term-memory.py
│   ├── multimodal-inputs.py
│   ├── image.png
│   └── personal-chef-project.py
├── advanced-agent/
│   ├── mcp/
│   │   ├── mcp-server.py
│   │   └── mcp-client.py
│   ├── context-and-state.py
│   ├── multi-agent-system.py
│   └── wedding-planner.py
├── production-ready-agent/
│   ├── managing-long-conversations.py
│   ├── managing-long-conversations-using-before-agent.py
│   ├── human-in-the-loop.py
│   ├── dynamic-agents.py
│   ├── dynamic-agents-advanced.py
│   ├── dynamic-agents-with-models.py
│   └── email-assistant.py
├── src/
│   └── langchain_academy_learn/
│       └── __init__.py
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

The root folder name depends on your local checkout; the GitHub repository is named `langchain-python-fundamentals`. A local `.env` is ignored by Git. `resources/Chinook.db` is referenced by two scripts but neither the directory nor database is included in the repository.

## Installation and environment setup

### 1. Install uv and clone the repository

Install uv using its [official installation instructions](https://docs.astral.sh/uv/getting-started/installation/). Then:

```bash
git clone https://github.com/therealvishnuvinayan/langchain-python-fundamentals.git
cd langchain-python-fundamentals
uv python install 3.14
uv sync --locked
```

`uv sync --locked` creates or synchronizes `.venv` using the checked-in dependency resolution. It fails if the lockfile needs updating, preserving the existing lockfile. See [uv's locking and syncing documentation](https://docs.astral.sh/uv/concepts/projects/sync/).

### 2. Configure environment variables

Create a `.env` file in the repository root with your own values. The following values are placeholders only:

```dotenv
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here
```

| Variable | Required for |
| --- | --- |
| `OPENAI_API_KEY` | Every exercise that invokes an OpenAI agent/model, including the MCP client |
| `TAVILY_API_KEY` | `tools.py`, `personal-chef-project.py`, the MCP server/client example, `wedding-planner.py`, and `dynamic-agents-advanced.py` |

The scripts load environment variables with `dotenv.load_dotenv()`. Tavily is initialized at startup in the listed exercises, so provide its key even when a particular request may only use another tool. Keep real credentials out of version control; `.env` is already ignored. No `.env.example` is supplied.

The active scripts use OpenAI models; an Anthropic key is not required merely because its integration is installed. The email assistant uses fixed demo credentials in `EmailContext`, not additional environment variables. Use only dummy credentials for that simulation.

### 3. Supply the database for SQL exercises

To run the wedding planner or role-based tool-selection exercise, supply a populated **Chinook SQLite sample database** at this path, relative to the repository root:

```text
resources/Chinook.db
```

Create the `resources/` directory and place the database there before running either script. An empty SQLite file will not supply the required artist, track, and related tables. The wedding planner explicitly exits if the file is absent; the role-based exercise also opens its database during startup.

The other exercises do not require this database. The multimodal sample image is already included, and the MCP client starts its local stdio server automatically.

## Running the exercises

Run the following commands **from the repository root**, one exercise at a time. `uv run --locked` selects the project environment without manual activation. Agent invocations call external services and require valid keys and access to the configured model IDs.

### Module 1

```bash
uv run --locked python create-agent/foundational_models.py
uv run --locked python create-agent/tools.py
uv run --locked python create-agent/short-term-memory.py
uv run --locked python create-agent/personal-chef-project.py
```

For the multimodal exercise, change the working directory so `image.png` resolves correctly. Starting from the repository root:

```bash
cd create-agent
uv run --locked python multimodal-inputs.py
cd ..
```

### Module 2

```bash
uv run --locked python advanced-agent/mcp/mcp-client.py
uv run --locked python advanced-agent/context-and-state.py
uv run --locked python advanced-agent/multi-agent-system.py

# Requires resources/Chinook.db and access to the configured Kiwi MCP endpoint
uv run --locked python advanced-agent/wedding-planner.py
```

The MCP client handles the server subprocess; a second terminal is unnecessary. The server can also be started with `uv run --locked python advanced-agent/mcp/mcp-server.py` for an external stdio MCP client, but it is a protocol server rather than an interactive chat interface.

### Module 3

```bash
uv run --locked python production-ready-agent/managing-long-conversations.py
uv run --locked python production-ready-agent/managing-long-conversations-using-before-agent.py
uv run --locked python production-ready-agent/dynamic-agents.py
uv run --locked python production-ready-agent/dynamic-agents-with-models.py
uv run --locked python production-ready-agent/email-assistant.py

# Requires resources/Chinook.db
uv run --locked python production-ready-agent/dynamic-agents-advanced.py
```

The standalone Human-in-the-Loop script is an illustrative sequence of decision examples:

```bash
uv run --locked python production-ready-agent/human-in-the-loop.py
```

It submits approve, reject, and edit resumes one after another without checking for a fresh interrupt, then reads `response['__interrupt__']` unconditionally. It may fail once an interrupt has been resolved. Use `email-assistant.py` to explore the implemented interactive approval loop, which checks for interrupts and asks for `y` or `n` for each requested action.

### Interactive sessions and package entry point

The short-term memory, personal chef, context/state, wedding planner, dynamic model-selection, and email assistant scripts accept terminal input. Enter **`q`** at their chat prompt to exit. Conversation state resets when the process ends.

Example prompts:

| Exercise | Try |
| --- | --- |
| Short-term memory | “My favorite color is green.” followed by “What is my favorite color?” |
| Personal chef | “Find a vegetarian dinner recipe using chickpeas and spinach.” |
| Context and state | “Change my favorite color to blue.” followed by “What are my color preferences?” |
| Wedding planner | “Plan a wedding from Dubai to Rome for 40 guests, with a jazz playlist.” |
| Email assistant | Authenticate with the dummy values defined in `EmailContext`, then ask to check the inbox and draft a reply. Review the proposed send action. |

The package also exposes a scaffold command:

```bash
uv run --locked langchain-academy-learn
```

It only prints `Hello from langchain-academy-learn!`; the learning exercises are launched through their individual files.

## Implementation boundaries

| Area | Current scope |
| --- | --- |
| Persistence | `InMemorySaver` retains conversation state only while its Python process runs. There is no durable checkpoint backend or long-term memory store. |
| Email and authentication | Inbox contents and send results are simulated. Authentication compares input with fixed demo context values; there is no real email provider, credential store, or identity service. |
| Role-based tool access | `dynamic-agents-advanced.py` filters tools shown to the model using a caller-supplied role. It does not authenticate that role or implement a complete authorization system. |
| SQL access | The wedding planner opens SQLite read-only. The role-based SQL exercise uses a regular SQLAlchemy connection without the same read-only restriction. Use a disposable sample database. |
| Conversation deletion | The `before_agent` exercise removes tool messages from a constructed history. General tool-calling histories also require preserving valid relationships between tool calls and responses. |
| External services | OpenAI, Tavily, the fetched GitHub README, and Kiwi MCP require network access. Model access and remote endpoint availability are not established by the source code alone. |
| Repository coverage | No application UI, automated test suite, evaluation pipeline, deployment configuration, or explicit LangSmith observability workflow is included. |

## Key learning outcomes

Through these exercises, I practiced:

- Building agents from model configuration, prompts, typed tools, and message histories.
- Returning structured data and supplying images alongside text.
- Separating runtime context from mutable conversation state and updating that state through tools.
- Connecting MCP capabilities and delegating focused tasks to specialist agents.
- Managing model context with summarization and message-removal middleware.
- Adapting prompts, available tools, and models using runtime information.
- Combining simulated access checks with human approval before an agent action.
- Recognizing the limits of in-memory demos, prompt-only constraints, and simulated integrations when considering production use.

## Author

**Vishnu Vinayan**

- GitHub: [@therealvishnuvinayan](https://github.com/therealvishnuvinayan)
- Email: [therealvishnuvinayan@gmail.com](mailto:therealvishnuvinayan@gmail.com)
- Project: [langchain-python-fundamentals](https://github.com/therealvishnuvinayan/langchain-python-fundamentals)

Author details are preserved from the project's package metadata; the GitHub profile and repository match the configured origin.

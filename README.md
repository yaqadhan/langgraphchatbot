# LangGraph Chatbot (Bayan Agent)


A Python chatbot using LangGraph with tool use, human-interrupts, and a simple Flask server that mimics OpenAI Chat Completions API. Also includes a CLI runner for local conversations with human-in-the-loop when needed.

Repo: `https://github.com/yaqadhan/langgraphchatbot.git`

## Features
- **LangGraph orchestration** with `StateGraph`, `ToolNode`, and in-memory checkpointing
- **Alyaqadhan Agent** system prompt with guardrails (normal mode vs Task mode)
- **Tools**:
  - `tavily_search`: fetch up-to-date info from the web
  - `human_assistance`: interrupt graph and request human input for complex decisions
  - `get_time`: current timestamp in ISO format
  - `get_weather`: demo current weather via Open-Meteo
  - `math_solver`: safe evaluation of simple expressions
- **Flask server** with OpenAI-compatible endpoints
- **CLI runner** with human-interrupt resume flow

## Project Layout
```
chatbot/
├─ app.py                 # Flask server exposing OpenAI-style endpoints
├─ main.py                # CLI runner with human-in-the-loop resume
├─ requirements.txt
├─ src/
│  ├─ __init__.py
│  ├─ agent_handler.py    # Bridges HTTP payloads to graph + guardrails
│  ├─ config.py           # LLM factory (Together/OpenAI-compatible)
│  ├─ graph.py            # Graph assembly (nodes, tools, edges)
│  ├─ nodes.py            # Core chatbot node + mode guardrails
│  ├─ state.py            # TypedDict state with message accumulator
│  └─ tools.py            # Tool definitions (tavily_search, human_assistance)
└─ README.md           # This file
```

## Prerequisites
- Python 3.10+
- Git

## Setup
```bash
# (optional) create a virtual environment
python -m venv .venv
# Windows PowerShell
. .venv/Scripts/Activate.ps1
# or CMD
.venv\Scripts\activate.bat

# install dependencies
pip install -r requirements.txt
```

## Configuration
This project uses an OpenAI-compatible LLM via LangChain. The current factory (`src/config.py`) is set to use a Together-compatible configuration with the `ChatOpenAI` interface.

Set these environment variables (e.g., in a `.env` file in the repo root):
```
TOGETHER_API_KEY=your_api_key
TOGETHER_API_URL=https://api.together.xyz/v1 # or your compatible base URL
```
You can change the `model`, `base_url`, and other parameters in `src/config.py` to point at your desired provider.

## Running the Flask Server
```bash
python app.py
```
Server defaults:
- Host: `0.0.0.0`
- Port: `5000`
- CORS: permissive (for local/front-end testing)

### API Endpoints (OpenAI-style)
- GET `/v1/models` (alias `/models`) — returns a single model `Agent` used by the app
- POST `/v1/chat/completions` (alias `/chat/completions`)
  - Body example:
    ```json
    {
      "model": "Agent",
      "messages": [
        { "role": "user", "content": "Hello!" }
      ],
      "stream": false
    }
    ```
  - Streaming with `"stream": true` uses Server-Sent Events (SSE) and returns OpenAI-style chunks.

The server calls `AgentHandler.handle()`, which invokes the LangGraph and applies output guardrails:
- Normal mode: Strip follow-up sections and avoid JSON-only outputs
- Task mode: If message starts with `### Task:`, prefer JSON outputs when appropriate

## Running the CLI
```bash
python main.py
```
- Type messages and press Enter
- Exit with `quit`, `exit`, or `q`
- If a node requests human assistance, you’ll be prompted to input an expert response; the graph will then resume

## How It Works
- `src/graph.py` builds a graph with a `chatbot` node and a `tools` node
- `src/nodes.py` defines the system prompt and mode guardrails:
  - Normal mode: direct, concise answers; no unsolicited follow-ups or JSON
  - Task mode: when the user message starts with `### Task:`, the model may return JSON (e.g., `{ "follow_ups": [...] }`)
- `src/tools.py` defines:
  - `tavily_search(query: str)`: fetch current info
  - `human_assistance(query: str)`: triggers a `langgraph.types.interrupt` so a human can inject an answer
- `src/agent_handler.py` bridges HTTP payloads to the graph, enforces formatting, and returns clean responses

## Example Requests
- Normal mode (HTTP):
  ```bash
  curl -X POST http://localhost:5000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "Agent",
      "messages": [{"role": "user", "content": "What is the capital of Oman?"}],
      "stream": false
    }'
  ```

- Task mode (HTTP):
  ```bash
  curl -X POST http://localhost:5000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "Agent",
      "messages": [{"role": "user", "content": "### Task: Suggest 3-5 relevant follow-up questions about data governance"}],
      "stream": false
    }'
  ```

## Notes & Tips
- The `.gitignore` excludes virtualenvs, caches, logs, and editor/system files
- Adjust temperature, timeouts, and retries in `src/config.py`
- Add more tools to `get_tools()` for additional capabilities

## License
Add your preferred license (e.g., MIT) in a `LICENSE` file.

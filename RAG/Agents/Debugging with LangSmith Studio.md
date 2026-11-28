# Debugging with LangSmith Studio

> **Agents series · Lecture 4** — Previous: [Streaming](Streaming.md)

**Goal:** run your graph in a **visual debugger**. You can see the graph as a diagram, send it input, **pause** before or after any node, look at the state at each step, **edit** that state, and **re-run** from there. You do all of this in a web UI, without writing debugging code.

The tool is **Studio**, which the lecture calls LangGraph Studio and the current docs call **LangSmith Studio**. You start a local server with `langgraph dev`, and Studio opens in the browser and connects to it.

This note covers:
- **The concepts (§1–3):** why graphs need a debugger, how Studio connects to your code, and what changed since the lecture.
- **The setup (§4):** the project folder, `agent.py`, `langgraph.json`, and `langgraph dev`.
- **Using Studio (§5):** a simple chatbot, then an agent with a tool, where you pause before the tool, change its input, and continue.
- **Under the hood (§6):** the same debugging steps in plain Python.
- **Troubleshooting (§7).**

---

## 1. Why a debugger for graphs?

A graph has many steps: the LLM decides, a tool runs, the LLM answers. When the final answer is wrong, you need to know **which step** went wrong:
- Did the LLM call the tool with the wrong arguments?
- Did the tool return something unexpected?
- Would a different prompt or input have fixed it?

You could add `print()` statements to every node, but Studio gives you this out of the box:

| Studio shows or lets you… | Which answers… |
|---|---|
| The graph as a diagram, with the current node highlighted | "Which path did the run take?" |
| The state after each node | "What did this node output?" |
| **Interrupts** (breakpoints) before or after a node | "Stop here so I can look" |
| **Edit node state → Fork** | "What if this node had output something else?" |
| **Re-run from here** | "Run it again from this point" |
| Threads | "Show me this whole conversation" |

**Analogy:** it is the breakpoint debugger from VS Code, except that you step through **nodes**, not lines of code.

## 2. How the pieces fit together

```mermaid
flowchart LR
    subgraph Local["Your computer"]
        A["agent.py<br/>(your graphs)"] --> L["langgraph.json<br/>(where the graphs are)"]
        L --> S["langgraph dev<br/>→ local Agent Server<br/>http://127.0.0.1:2024"]
    end
    B["Studio in the browser<br/>smith.langchain.com/studio"] <-- "sends input, reads state" --> S
```

1. You write your graph in a normal `.py` file.
2. `langgraph.json` tells the server **which variable in which file** is the graph.
3. `langgraph dev` starts a local **Agent Server**. This is the same server used when an agent is deployed, running here in development mode.
4. **Studio** is a web page on the LangSmith site that connects to your **local** server. Your code runs on your machine. You need a free LangSmith account to open the page.

## 3. What changed since the lecture was recorded

Checked against **langgraph-cli 0.4.44** and **langgraph 1.2.24**.

| Lecture used | Now |
|---|---|
| "LangGraph Studio" inside "LangGraph Platform" | **LangSmith Studio**. The platform is now **LangSmith Deployment**, and the local server is called the **Agent Server**. `langgraph dev` and the Studio URL haven't changed |
| One graph at a time, switched by editing which function `agent = …` calls | Register **every graph** in `langgraph.json` and pick one from a dropdown in Studio. No code edits needed (§4.4) |
| `load_dotenv()` inside the graph file | Not needed: the `env` key in `langgraph.json` loads the `.env` file for the server |
| A custom `State` with `Annotated[list, add_messages]` | `MessagesState`, which is the same thing built in. Studio's **Chat mode** needs a state that includes or extends `MessagesState` |
| A hand-written `should_continue` router | `tools_condition` from `langgraph.prebuilt`, as in the [ReAct lecture](Agents%20And%20ReACT%20Agent%20Architecture.md) |
| `ChatOpenAI(model="gpt-4o")` | Any tool-calling chat model works. These notes use `ChatGroq(model="openai/gpt-oss-120b")` to match the earlier ones |
| The env var the lecture spells as "login_api_key" | `LANGSMITH_API_KEY` (the older `LANGCHAIN_API_KEY` name comes from earlier docs) |

---

## 4. Setup

### 4.1 Project layout

```text
Agents/
├── .env                  ← API keys (in the parent folder, so several projects can share it)
└── debugging/
    ├── agent.py          ← your graphs
    ├── langgraph.json    ← tells the server where the graphs are
    └── requirements.txt  ← packages the project needs
```

### 4.2 `.env`

```bash
GROQ_API_KEY=gsk_...
LANGSMITH_API_KEY=lsv2_...      # recommended: lets your runs show up as traces in LangSmith
LANGSMITH_TRACING=true
```

The server starts without a LangSmith key. You still need to be **logged in to LangSmith in the browser** to open Studio.

### 4.3 `agent.py`: two graphs in one file

```python
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)


# ---------- Graph 1: a simple chatbot ----------
def call_model(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

def make_chatbot():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model)
    builder.add_edge(START, "agent")
    builder.add_edge("agent", END)
    return builder.compile()            # no checkpointer: the server adds its own


# ---------- Graph 2: an agent that can call a tool ----------
@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

llm_with_tools = llm.bind_tools([add])

def call_model_with_tools(state: MessagesState):
    return {"messages": [llm_with_tools.invoke(state["messages"])]}

def make_tool_agent():
    builder = StateGraph(MessagesState)
    builder.add_node("agent", call_model_with_tools)
    builder.add_node("tools", ToolNode([add]))
    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition)   # tool call? → "tools", otherwise → END
    builder.add_edge("tools", "agent")
    return builder.compile()


# The variables that langgraph.json points to
chatbot = make_chatbot()
tool_agent = make_tool_agent()
```

Points to notice:
- **The last two lines matter most.** The server imports `agent.py` and reads the variables named in `langgraph.json`, here `chatbot` and `tool_agent`. Everything else in the file (imports, functions, the tool) just runs as part of the import.
- **Don't compile with a checkpointer.** In the [memory lecture](Agent%20memory.md) we wrote `compile(checkpointer=InMemorySaver())`. The server provides persistence itself, so it **refuses to start** if you pass your own checkpointer:
  ```text
  Graph 'chatbot' failed to load: ValueError: Heads up! Your graph 'chatbot' from './agent.py'
  includes a custom checkpointer ... With LangGraph API, persistence is handled automatically
  by the platform ... please remove the custom checkpointer ...
  Application startup failed. Exiting.
  ```
  Threads and memory still work in Studio, because the server provides them.

### 4.4 `langgraph.json`: tell the server where the graphs are

```json
{
  "dependencies": ["."],
  "graphs": {
    "chatbot": "./agent.py:chatbot",
    "tool_agent": "./agent.py:tool_agent"
  },
  "env": "../.env"
}
```

| Key | Meaning |
|---|---|
| `dependencies` | Where the project's packages are listed. `"."` means this folder (its `requirements.txt` or `pyproject.toml`). `langgraph dev` uses the packages already installed in your environment. This list matters when the project is built for deployment |
| `graphs` | `"name shown in Studio": "./file.py:variable"`. You choose the name. After the colon comes the **variable** that holds the compiled graph. Add as many graphs as you like |
| `env` | The path to the `.env` file. `"../.env"` means "one folder up". It can also be a dict of `{"NAME": "value"}` |

To check the file, run `langgraph validate`:

```text
Configuration file …/debugging/langgraph.json is valid. (2 graphs found)
```

### 4.5 Install and run

The CLI needs **Python 3.11 or newer**.

```bash
pip install -U "langgraph-cli[inmem]" langgraph langchain-groq
cd debugging
langgraph dev
```

```text
- 🚀 API: http://127.0.0.1:2024
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- 📚 API Docs: http://127.0.0.1:2024/docs

This in-memory server is designed for development and testing.
For production use, please use LangSmith Deployment.
```

- The `[inmem]` extra is what lets `langgraph dev` run without Docker or a database.
- Studio opens in your browser automatically. If it doesn't, open the **Studio UI** link.
- **Safari** (and some networks) block pages from connecting to `localhost`. Use `langgraph dev --tunnel` instead.
- **Port already in use?** Run `langgraph dev --port 8000`. The Studio link changes to `…?baseUrl=http://127.0.0.1:8000`.
- **Hot reload:** when you **save** `agent.py`, the server reloads it automatically. Changes to `langgraph.json`, such as adding a graph, need a restart: press Ctrl+C, then run `langgraph dev` again.

---

## 5. Using Studio

### 5.1 The basics

- **Pick a graph:** each graph in `langgraph.json` appears as an **assistant**. Choose `chatbot` or `tool_agent` from the selector.
- **Two modes:**
  - **Graph** mode shows the full diagram, every node and the state at each step. Use it for debugging.
  - **Chat** mode is a plain chat window, handy for quickly testing how the agent behaves.
- **Input:** in Graph mode, the **Input** section shows a form built from your state. With `MessagesState`, you add messages and pick a type: Human, AI, System or Tool. **View Raw** switches to a JSON editor. Click **Submit** to run.
- **Threads:** every run belongs to a **thread**, which is a conversation (the same idea as `thread_id` in the [memory lecture](Agent%20memory.md)). Use **+ New Thread** to start fresh.
- **The state view** can show **Pretty** or **JSON**, and you can expand or collapse each node's output.

### 5.2 Example 1: the chatbot

1. Select **`chatbot`**. The diagram shows `START → agent → END`.
2. Add a Human message, "Hi, I'm Sara", and click **Submit**.
3. Watch the run move through the diagram. Under the `agent` node you see its output: the AI's reply, added to `messages`.
4. In the **same thread**, send "What's my name?". The answer is "Sara", because the thread kept the history. The server did that for you, with no checkpointer in your code.

### 5.3 Example 2: pause the agent before it calls a tool

This is the main debugging workflow. The question is "What is 10 + 10?". We'll stop the run **before the tool runs**, change what the LLM asked for, and let it continue.

**Step 1: select `tool_agent`.** The diagram shows the ReAct loop: `START → agent`. From `agent`, two dotted (conditional) edges lead to `tools` and to `END`, and `tools` leads back to `agent`.

**Step 2: set a breakpoint.** Click **Interrupt**, select the `tools` node, and choose to pause **before** it runs.

**Step 3: run it.** Send the Human message "What is 10 + 10?" and click **Submit**. The run stops before `tools`. The state shows the AI's tool call:

```text
ai: tool_calls = [{'name': 'add', 'args': {'a': 10, 'b': 10}}]
next: ['tools']          ← paused, waiting to run "tools"
```

**Step 4: change the input (Edit node state, then Fork).** Next to the `agent` node, click **Edit node state**. Change the arguments to `{"a": 20, "b": 10}` and click **Fork**. This creates a **new branch** from that checkpoint. The original run is kept, so you can compare the two.

**Step 5: continue.** Click **Continue** in the thread log. Now:

| Node | Output |
|---|---|
| `tools` | `add(20, 10)` → `30` |
| `agent` | "The sum of 20 and 10 is 30." |
| → `END` | Done |

**Step 6: remove the breakpoint.** Turn off the interrupt and ask "What is 10 + 100?". The run now goes straight through, `agent → tools → agent → END`, and answers 110.

> **Why did the lecture keep asking to "Continue"?** Interrupts were set on the nodes, so the run paused at every step. Interrupt only the node you want to inspect, or none at all for a normal run.

### 5.4 Ways to change and replay a run

| Action | What it does | Use it to… |
|---|---|---|
| **Edit node state → Fork** | Change a node's output and continue from there as a new branch | Test "what if the tool got 20 instead of 10?" or "what if the LLM had answered differently?" |
| **Re-run from here** | Re-run from a checkpoint **without** editing anything | Try again after changing the code or the assistant's configuration |
| Chat mode: **Edit node state** on a human message | Rewrite what the user said and continue from there | Test how a reworded question changes the answer |
| Chat mode: **retry icon** on an AI message | Generate that reply again | Check how stable the answer is |

**Example from the lecture:** ask "Is 1000 greater than 10000?", get "No". Then edit the human message to "Is 10000 greater than 1000?" and fork, without starting a new conversation.

### 5.5 More things Studio can do (for reference)

| Feature | Where |
|---|---|
| Iterate on prompts | Make the prompt configurable in your graph, then edit it in Studio's configuration (gear icon on the node) |
| Try a single LLM call in the **Playground** | **View LLM Runs** on a node, then open the run in the Playground |
| Test the graph on a dataset | **Run experiment** (top right), then pick a LangSmith dataset |
| Save good examples for later evaluation | **Add to Dataset** |
| Debug a run that happened in production | Open its trace in LangSmith, then **Run in Studio** (or **Clone thread locally**) |

---

## 6. Under the hood: the same debugging in code

Every Studio button corresponds to a LangGraph feature you can also call yourself. Here is Example 2 in plain Python. Outside the server you **do** need a checkpointer, because pausing requires saved state:

```python
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

graph = builder.compile(checkpointer=InMemorySaver())     # builder = the tool_agent graph from §4.3
config = {"configurable": {"thread_id": "debug-1"}}

# 1. Interrupt before "tools"
graph.invoke({"messages": [HumanMessage("What is 10 + 10?")]}, config, interrupt_before=["tools"])
state = graph.get_state(config)
state.next                                  # ('tools',)  ← paused here
state.values["messages"][-1].tool_calls     # [{'name': 'add', 'args': {'a': 10, 'b': 10}, ...}]

# 2. Edit node state (fork): change the tool's arguments
ai_msg = state.values["messages"][-1]
ai_msg.tool_calls[0]["args"] = {"a": 20, "b": 10}
graph.update_state(config, {"messages": [ai_msg]}, as_node="agent")

# 3. Continue: passing None as the input means "resume"
result = graph.invoke(None, config)
result["messages"][-1].content              # 'The sum of 20 and 10 is 30.'
```

| In Studio | In code |
|---|---|
| Interrupt before/after a node | `interrupt_before=[...]` / `interrupt_after=[...]`, passed to `invoke`/`stream` or to `compile` |
| The state panel | `graph.get_state(config)` |
| Thread history | `graph.get_state_history(config)` |
| Edit node state → Fork | `graph.update_state(config, values, as_node="agent")` |
| Continue | `graph.invoke(None, config)` |
| Thread | `config = {"configurable": {"thread_id": ...}}` |

`update_state` keeps the same message `id`, so the `add_messages` reducer **replaces** the AI message instead of adding a second one.

> These **static** interrupts are meant for **debugging**. To pause a graph for a human to approve something in a real app, use the `interrupt()` function. That's human-in-the-loop, covered in a later lecture.

## 7. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `Graph '…' failed to load … includes a custom checkpointer`, then the server exits | The graph was compiled with `checkpointer=...` | Remove it. The server provides persistence (§4.3) |
| Studio can't connect to the server | Safari, or a network that blocks `localhost` | `langgraph dev --tunnel` |
| Your code change doesn't show up | The file isn't saved, or you changed `langgraph.json` | Save the file. Restart `langgraph dev` after editing `langgraph.json` |
| A graph is missing from Studio | The name or variable in `graphs` doesn't match your file | Check `"./agent.py:variable"`, then run `langgraph validate` |
| An API-key error when you run | The `env` path is wrong | Run `langgraph dev` from the folder that contains `langgraph.json`. Paths like `../.env` are relative to it |
| `langgraph dev` fails, or reports that in-memory mode isn't installed | The CLI was installed without `[inmem]`, or Python is older than 3.11 | `pip install -U "langgraph-cli[inmem]"` on Python 3.11+ |

---

## Summary

| Step | What | Command / code |
|---|---|---|
| 1 | Write the graph(s) and compile **without** a checkpointer | `chatbot = builder.compile()` |
| 2 | Point the server at them | `langgraph.json`: `"graphs": {"chatbot": "./agent.py:chatbot"}` |
| 3 | Load the API keys | `langgraph.json`: `"env": "../.env"` |
| 4 | Install the CLI (Python 3.11+) | `pip install -U "langgraph-cli[inmem]"` |
| 5 | Start the server and Studio | `langgraph dev` (Safari: `--tunnel`) |
| 6 | Debug | Interrupt → Submit → inspect → Edit node state → Fork → Continue |

## Key takeaways

- **Studio** (now **LangSmith Studio**) is a visual debugger for graphs. It shows the diagram, the state after each node, and lets you pause, edit and replay runs.
- `langgraph dev` starts a **local Agent Server**. Studio is a web page that connects to it, while your code stays on your machine.
- `langgraph.json` maps **graph names** to **`./file.py:variable`** and points to your **`.env`**. List several graphs to switch between them in Studio.
- **Don't add a checkpointer** to graphs served by `langgraph dev`, or the server won't start. It provides threads and persistence itself.
- **Interrupt** pauses before or after a node. **Edit node state → Fork** changes a node's output and branches from there. **Continue** resumes the run.
- Every Studio action corresponds to code: `interrupt_before`, `get_state`, `update_state(..., as_node=...)` and `invoke(None, config)`.
- Saving the `.py` file reloads it automatically. Changing `langgraph.json` needs a restart.

> **How this was checked:** I installed `langgraph-cli[inmem]` 0.4.44 and `langgraph` 1.2.24 on Python 3.14, and ran `langgraph validate` and `langgraph dev` on the project in §4. I then drove the server through its API, the same API Studio uses: both graphs loaded, and interrupt before `tools` → edit the args to 20 + 10 → fork → continue returned 30. I also confirmed that hot reload works on save and that a graph compiled with a checkpointer stops the server from starting. The LLM was a scripted stand-in, since there are no API keys here. I didn't click through the Studio web page itself, so the button names come from the current Studio docs.

**Sources** (read 2026-11-28): LangChain docs, [Run a local server](https://docs.langchain.com/oss/python/langgraph/local-server), [LangGraph CLI and `langgraph.json`](https://docs.langchain.com/langsmith/cli), [Studio overview](https://docs.langchain.com/langsmith/studio), [How to use Studio](https://docs.langchain.com/langsmith/use-studio), [Studio observability](https://docs.langchain.com/langsmith/observability-studio), [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) and [Time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel).

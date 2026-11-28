# Streaming in LangGraph

> **Agents series · Lecture 3** — Previous: [Agent memory](Agent%20memory.md)

**Goal:** show results to the user **while the graph is still running**, instead of making them wait for the whole run to finish. LangGraph does this with **`.stream()`** (sync) and **`.astream()`** (async). A **stream mode** decides *what* gets sent: the whole state, only what changed, or the LLM's tokens one by one.

This note covers:
- **The concepts (§1–3):** why stream, what changed since the lecture, and the two main modes, `values` and `updates`.
- **Streaming with `.stream()` (§4):** `values` vs `updates` on a pipeline and on a chatbot with memory, then token streaming.
- **Streaming with `.astream()` (§5):** the async version, `astream_events` for seeing everything that happens inside a run, and a web-server example.

---

## 1. Why stream?

`graph.invoke(...)` runs the **whole** graph and returns **once, at the end**. For a chatbot that takes 10 seconds, the user stares at a blank screen for 10 seconds.

Streaming sends pieces back **as they are produced**:
- After each **node** finishes, so you can show progress, like "✔ searched the web… ✔ summarised…".
- After each **token** the LLM generates, which gives the "typing" effect you see in ChatGPT.

| Method | Sync / async | Returns |
|---|---|---|
| `graph.invoke(input, config)` | Sync | The final state, once, at the end |
| `graph.stream(input, config, stream_mode=...)` | Sync, used with `for` | A sequence of chunks while the graph runs |
| `graph.astream(input, config, stream_mode=...)` | Async, used with `async for` | The same chunks, without blocking other work |
| `graph.astream_events(input, config, version="v2")` | Async, used with `async for` | **Every** internal event: node start/end, LLM start/end, each token |

## 2. What changed since the lecture was recorded

Checked against **LangGraph 1.2.24** and **langchain-core 1.8.5**. Every snippet below was run on these versions.

| Lecture used | Now |
|---|---|
| `graph.stream(..., stream_mode="updates")` printing raw chunks | Add **`version="v2"`** (LangGraph ≥ 1.1). Every chunk is then the same dict, `{"type", "ns", "data"}`, whatever the mode. Without it you get the old "v1" format, where the shape changes with the options you pass. See §4.1 |
| `.astream_events(...)` to stream LLM tokens | The docs now recommend **`stream_mode="messages"`** for tokens (§4.4). `astream_events(version="v2")` still works and is not deprecated. Use it to see *every* event while debugging (§5.2) |
| `MemorySaver` | `InMemorySaver`. `MemorySaver` is kept only for backwards compatibility |
| A custom `State` with `Annotated[list, add_messages]` | `MessagesState`, the built-in class with exactly that field. The custom version still works |
| Groq `qwen-qwq-32b` / `qwen-2.5-32b` | Shut down. Use a current Groq model such as `openai/gpt-oss-120b`. `llama-3.3-70b-versatile`, used in earlier notes, was shut down on 2026-08-16 |

## 3. The two main stream modes: `updates` vs `values`

The `stream_mode` parameter decides **what is sent after each node runs**:

| Mode | Sends after each node | Think of it as |
|---|---|---|
| **`updates`** | Only **what that node returned**, labelled with the node name | The *diff*: "what just changed?" |
| **`values`** | The **full state**: everything saved so far | A *snapshot*: "what does everything look like now?" |

**Analogy:** a shared Google Doc. `updates` is the notification "Ali added a paragraph: *…*". `values` is the full document after each edit.

### A picture of the difference

Take a pizza-order graph with three nodes. Each one appends a line to a `log` list in the state:

```mermaid
flowchart LR
    S([START]) --> A[take_order] --> B[bake] --> C[deliver] --> E([END])
```

| Moment | `updates` sends | `values` sends |
|---|---|---|
| Before any node runs | *(nothing)* | `log: []`, the input |
| After `take_order` | `{take_order: log ["Order received"]}` | `log: ["Order received"]` |
| After `bake` | `{bake: log ["Pizza baked"]}` | `log: ["Order received", "Pizza baked"]` |
| After `deliver` | `{deliver: log ["Pizza delivered"]}` | `log: ["Order received", "Pizza baked", "Pizza delivered"]` |

Two things to notice:
- `updates` sends **only the new piece**, and says **which node** produced it.
- `values` sends **everything accumulated so far**. It also sends the **input state first**, so with N nodes you get **N + 1** chunks instead of N.

---

## 4. Streaming the responses with the `stream` method

### 4.1 The chunk format (`version="v2"`)

With `version="v2"`, **every** chunk is a dictionary with the same keys:

```python
{
    "type": "updates",   # which stream mode produced this chunk
    "ns": (),            # namespace: () = the main graph (filled in for subgraphs)
    "data": {...},       # the actual content; its shape depends on the mode
}
```

| `type` | What `chunk["data"]` contains |
|---|---|
| `"updates"` | `{node_name: what_the_node_returned}` |
| `"values"` | The full state dict |
| `"messages"` | A tuple `(token, metadata)` |

You always read `chunk["type"]` and `chunk["data"]`, so your loop doesn't change when you switch or combine modes.

> **Default mode:** if you leave out `stream_mode`, a `StateGraph` streams `updates`.

### 4.2 Example 1: a pipeline without an LLM

This example needs no API key, so you can paste it and run it straight away.

```python
import operator
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class OrderState(TypedDict):
    order: str
    status: str
    log: Annotated[list[str], operator.add]   # reducer: new items are appended, not overwritten

def take_order(state: OrderState):
    return {"status": "ordered", "log": [f"Order received: {state['order']}"]}

def bake(state: OrderState):
    return {"status": "baked", "log": ["Pizza baked"]}

def deliver(state: OrderState):
    return {"status": "delivered", "log": ["Pizza delivered"]}

builder = StateGraph(OrderState)
builder.add_node("take_order", take_order)
builder.add_node("bake", bake)
builder.add_node("deliver", deliver)
builder.add_edge(START, "take_order")
builder.add_edge("take_order", "bake")
builder.add_edge("bake", "deliver")
builder.add_edge("deliver", END)
pizza = builder.compile()

order = {"order": "margherita", "log": []}
```

**`updates`: only what each node changed**

```python
for chunk in pizza.stream(order, stream_mode="updates", version="v2"):
    print(chunk["data"])
```

```text
{'take_order': {'status': 'ordered', 'log': ['Order received: margherita']}}
{'bake': {'status': 'baked', 'log': ['Pizza baked']}}
{'deliver': {'status': 'delivered', 'log': ['Pizza delivered']}}
```

Three nodes give three chunks. Each chunk holds **only that node's return value**.

**`values`: the full state each time**

```python
for chunk in pizza.stream(order, stream_mode="values", version="v2"):
    print(chunk["data"])
```

```text
{'order': 'margherita', 'log': []}
{'order': 'margherita', 'status': 'ordered', 'log': ['Order received: margherita']}
{'order': 'margherita', 'status': 'baked', 'log': ['Order received: margherita', 'Pizza baked']}
{'order': 'margherita', 'status': 'delivered', 'log': ['Order received: margherita', 'Pizza baked', 'Pizza delivered']}
```

This gives **four** chunks: the input first, then the full state after each node. The `log` grows each time.

**A practical use:** a progress display.

```python
for chunk in pizza.stream(order, stream_mode="updates", version="v2"):
    for node, update in chunk["data"].items():
        print(f"✔ {node:<10} → status = {update['status']}")
# ✔ take_order → status = ordered
# ✔ bake       → status = baked
# ✔ deliver    → status = delivered
```

### 4.3 Example 2: a chatbot with memory

Now a real LLM, plus a checkpointer so the chatbot remembers the conversation (see [Agent memory](Agent%20memory.md)).

```python
# pip install -U langgraph langchain-groq python-dotenv
from dotenv import load_dotenv
load_dotenv()                                     # reads GROQ_API_KEY from .env

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver

llm = ChatGroq(model="openai/gpt-oss-120b")

def chatbot(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

builder = StateGraph(MessagesState)               # state = {"messages": [...]}, appended via add_messages
builder.add_node("chatbot", chatbot)
builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "sara-1"}}   # required, because there's a checkpointer
```

**Turn 1 with `updates`: only the new AI reply**

```python
for chunk in graph.stream(
    {"messages": [HumanMessage("Hi, I'm Sara and I like chess")]},
    config,
    stream_mode="updates",
    version="v2",
):
    for node, update in chunk["data"].items():
        print(f"[{node}]", update["messages"][-1].content)
```

```text
[chatbot] Nice to meet you, Sara! Chess is a great game.
```

The chunk holds **only the AI message the `chatbot` node just added**. Your human message isn't in it, because no node returned it.

**Turn 2 (same thread) with `values`: the whole conversation**

```python
for chunk in graph.stream(
    {"messages": [HumanMessage("I also like tennis")]},
    config,
    stream_mode="values",
    version="v2",
):
    print([f"{m.type}: {m.content}" for m in chunk["data"]["messages"]])
```

```text
['human: Hi, I'm Sara and I like chess', 'ai: Nice to meet you, Sara! Chess is a great game.', 'human: I also like tennis']
['human: Hi, I'm Sara and I like chess', 'ai: Nice to meet you, Sara! Chess is a great game.', 'human: I also like tennis', 'ai: Tennis too? You like both brain and body sports.']
```

*(The model's wording will differ; the structure won't.)*

- **Chunk 1** is the state **before** the node runs: the history loaded by the checkpointer plus your new message.
- **Chunk 2** is the state **after** the node runs, with the AI's reply added.
- Every chunk has the **whole conversation**. That is the point of `values`, and also why it gets heavy for long chats.

> **Tip: a "duplicate" message?** If you run the same cell twice on the same `thread_id`, the message is stored twice, because memory keeps everything. To start clean, use a new `thread_id`.

**When to use which:**

| Use `updates` when… | Use `values` when… |
|---|---|
| You only care about the latest reply or step | You need the complete state after each step, e.g. to render the full chat |
| You want to know **which node** did what | The UI just redraws everything from the state |
| You want small chunks | Chunk size doesn't matter |

### 4.4 The typing effect: stream tokens with `stream_mode="messages"`

**The problem.** With `updates` and `values`, the AI reply arrives **in one piece, after the node has finished**. The LLM writes its answer piece by piece, but you only see it once the whole answer is done, so for a long answer the user still waits.

**The fix: `stream_mode="messages"`.** The name is misleading: this mode doesn't send whole messages. It sends the AI's reply in **small pieces called tokens** (a word or part of a word) **as soon as the LLM generates each one**. That is the typing effect.

Here is the same question asked both ways, so you can compare.

**With `updates`: the whole reply appears at once, at the end**

```python
for chunk in graph.stream(
    {"messages": [HumanMessage("Why is chess good for the brain?")]},
    config,
    stream_mode="updates",
    version="v2",
):
    print(chunk["data"]["chatbot"]["messages"][-1].content)
```

**With `messages`: the reply appears token by token**

```python
for chunk in graph.stream(
    {"messages": [HumanMessage("Why is chess good for the brain?")]},
    config,
    stream_mode="messages",
    version="v2",
):
    token, metadata = chunk["data"]          # (AIMessageChunk, info about where it came from)
    if token.content:                        # skip empty chunks
        print(token.content, end="", flush=True)   # end="" keeps the tokens on one line
```

What the user sees while the LLM is generating:

| Moment | With `updates` | With `messages` |
|---|---|---|
| 1 token generated | *(blank)* | `Chess` |
| 3 tokens generated | *(blank)* | `Chess teaches you` |
| 6 tokens generated | *(blank)* | `Chess teaches you to plan ahead` |
| LLM finished | `Chess teaches you to plan ahead.` | `Chess teaches you to plan ahead.` |

Both end with the same text. The difference is that with `messages` the user starts reading **immediately**.

To see the individual tokens, print each one on its own line with `print(repr(token.content))`:

```text
'Chess'
' teaches'
' you'
' to'
' plan'
' ahead'
'.'
```

*(The exact split depends on the model's tokenizer.)*

How it works:

- Each chunk's `data` is a pair `(token, metadata)`. `token` is an `AIMessageChunk` holding a small piece of text.
- The node calls `llm.invoke(...)`, **not** `llm.stream(...)`. LangGraph still captures the tokens as the model generates them. You don't have to change your nodes.
- `metadata["langgraph_node"]` names the node that called the LLM. Use it to filter when a graph has several LLM nodes, so that only the final answer reaches the user:

```python
    if token.content and metadata["langgraph_node"] == "chatbot":
        print(token.content, end="", flush=True)
```

### 4.5 Several modes at once

Pass a **list** of modes and branch on `chunk["type"]`:

```python
for chunk in graph.stream(
    {"messages": [HumanMessage("Hi")]},
    config,
    stream_mode=["messages", "updates"],
    version="v2",
):
    if chunk["type"] == "messages":
        token, _ = chunk["data"]
        print(token.content, end="", flush=True)          # live text
    elif chunk["type"] == "updates":
        print(f"\n✔ finished: {list(chunk['data'])}")    # which node just completed
```

```text
Hi again Sara!
✔ finished: ['chatbot']
```

### 4.6 Other stream modes (for reference)

| Mode | What it streams |
|---|---|
| `values` | Full state after each step (§4.2) |
| `updates` | What each node returned (§4.2) |
| `messages` | LLM tokens plus metadata (§4.4) |
| `custom` | Your own data, sent from inside a node with `get_stream_writer()`, e.g. "fetched 3 of 10 pages" |
| `checkpoints` | An event each time a checkpoint is saved. Needs a checkpointer |
| `tasks` | Task start/finish events with results and errors. Needs a checkpointer |
| `debug` | Everything: `checkpoints` plus `tasks` plus extra metadata |

If your graph contains **subgraphs**, add `subgraphs=True` to stream from inside them too. `chunk["ns"]` then tells you which subgraph a chunk came from.

---

## 5. Streaming the responses with the `astream` method

### 5.1 `astream`: the same thing, but async

`astream` takes exactly the same arguments as `stream` and yields the same chunks. The differences are `async for` instead of `for`, and the program **isn't blocked** while it waits for the LLM.

```python
async for chunk in graph.astream(
    {"messages": [HumanMessage("Give me one chess tip")]},
    config,
    stream_mode="messages",
    version="v2",
):
    token, metadata = chunk["data"]
    if token.content:
        print(token.content, end="", flush=True)
```

- **In Jupyter** you can write `async for` directly in a cell.
- **In a `.py` script**, wrap it in a function: `async def main(): ...`, then call `asyncio.run(main())`.

**Why use async?** A web server handles many users at once. With sync `stream`, one user's 10-second LLM call holds up a worker. With `astream`, the server serves other users while it waits. If you build an API, use `astream`.

For async all the way down, make the node async too:

```python
async def chatbot(state: MessagesState):
    return {"messages": [await llm.ainvoke(state["messages"])]}
```

> **Python < 3.11 caveat:** older Python can't pass LangGraph's context into async calls automatically. Token streaming from an async node then needs the config passed by hand: `async def chatbot(state, config): ... await llm.ainvoke(state["messages"], config)`. On Python 3.11+, you don't need this.

**Real-world example: a chat API that streams tokens to the browser (FastAPI)**

```python
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.get("/chat")
async def chat(q: str, thread_id: str):
    async def token_generator():
        async for chunk in graph.astream(
            {"messages": [HumanMessage(q)]},
            {"configurable": {"thread_id": thread_id}},
            stream_mode="messages",
            version="v2",
        ):
            token, metadata = chunk["data"]
            if token.content:
                yield token.content              # sent to the client immediately

    return StreamingResponse(token_generator(), media_type="text/plain")
```

The browser receives the answer piece by piece, which produces the typing effect.

### 5.2 `astream_events`: every event inside the run

The stream modes show the **graph's state** or the **LLM's tokens**. Sometimes you want to see **everything** that happens: when each node starts and ends, when the LLM is called, what it received and what it returned. `astream_events` emits one **event** for each of these moments.

```python
config = {"configurable": {"thread_id": "sara-2"}}
inputs = {"messages": [HumanMessage("Hi, I'm Sara and I like chess")]}

async for event in graph.astream_events(
    inputs,
    config,
    version="v2",                               # event schema version: use "v2"
):
    print(event["event"], "|", event["name"], "|", event["metadata"].get("langgraph_node"))
```

```text
on_chain_start       | LangGraph | None        ← the whole graph starts
on_chain_start       | chatbot   | chatbot     ← the chatbot node starts
on_chat_model_start  | ChatGroq  | chatbot     ← the LLM is called
on_chat_model_stream | ChatGroq  | chatbot     ← one token  ┐
on_chat_model_stream | ChatGroq  | chatbot     ← one token  │ repeated for every token
on_chat_model_stream | ChatGroq  | chatbot     ← …          ┘
on_chat_model_end    | ChatGroq  | chatbot     ← the LLM is done
on_chain_stream      | chatbot   | chatbot     ← the node emits its output
on_chain_end         | chatbot   | chatbot     ← the node is done
on_chain_stream      | LangGraph | None        ← the graph emits its output
on_chain_end         | LangGraph | None        ← the whole graph is done
```

Events **nest** like brackets: the graph wraps the node, and the node wraps the LLM call.

**What's inside each event:** a dictionary with these keys.

| Key | Meaning | Example |
|---|---|---|
| `event` | The type of event | `"on_chat_model_stream"` |
| `name` | What emitted it: the graph, a node, or the model class | `"chatbot"`, `"ChatGroq"` |
| `data` | The payload. Its key depends on the event (see the next table) | `{"chunk": AIMessageChunk(...)}` |
| `metadata` | Context, including **`langgraph_node`** (the node it ran in), `langgraph_step` and `thread_id` | `{"langgraph_node": "chatbot", ...}` |
| `run_id`, `parent_ids` | IDs that link an event to the run it belongs to | |
| `tags` | Tags you attached to the model or node | |

| Event type | When it fires | Look in `data` for |
|---|---|---|
| `on_chain_start` | A graph or node starts | `input` |
| `on_chat_model_start` | An LLM call starts | `input`: the messages sent to the model |
| `on_chat_model_stream` | The LLM produces a token | `chunk`: an `AIMessageChunk` |
| `on_chat_model_end` | The LLM call finishes | `output`: the full `AIMessage`, with token usage |
| `on_chain_stream` | A graph or node emits output | `chunk` |
| `on_chain_end` | A graph or node finishes | `output` |
| `on_tool_start` / `on_tool_end` | A tool runs (in agents with tools) | `input` / `output` |

**Example: tokens only.** Pick out one event type:

```python
async for event in graph.astream_events(inputs, config, version="v2"):
    if event["event"] == "on_chat_model_stream":
        print(event["data"]["chunk"].content, end="", flush=True)
```

**Example: a debug trace.** See what the model received and what it cost:

```python
async for event in graph.astream_events(inputs, config, version="v2"):
    kind = event["event"]
    if kind == "on_chain_start" and event["name"] == event["metadata"].get("langgraph_node"):
        print(f"▶ node '{event['name']}' started")
    elif kind == "on_chat_model_start":
        print(f"  LLM called with {len(event['data']['input']['messages'][0])} messages")
    elif kind == "on_chat_model_end":
        print(f"  LLM done, usage: {event['data']['output'].usage_metadata}")
    elif kind == "on_chain_end" and event["name"] == event["metadata"].get("langgraph_node"):
        print(f"■ node '{event['name']}' finished")
```

**Filter at the source** instead of with `if` statements:

```python
async for event in graph.astream_events(inputs, config, version="v2", include_types=["chat_model"]):
    ...   # only on_chat_model_start / _stream / _end
```

You can also filter with `include_names=["chatbot"]` or `include_tags=[...]`.

> **About `version`:** `version="v2"` is the current, stable event format. LangGraph 1.2 also has a `version="v3"` (and a sync `stream_events`), but it is marked **experimental and may change**. Stick with `v2` for now.

### 5.3 Which one should I use?

| I want to… | Use |
|---|---|
| Show the final reply typing out in a chat UI | `stream` / `astream` with `stream_mode="messages"` |
| Show progress ("step 2 of 3 done") | `stream_mode="updates"` |
| Redraw the full state after each step | `stream_mode="values"` |
| Stream from a web server (FastAPI, etc.) | `astream` (async) |
| See *everything* inside a run while debugging: LLM inputs, outputs, token usage, timings | `astream_events(version="v2")` |

`astream_events` is the most detailed, and also the noisiest. For most apps, `stream_mode="messages"` plus `"updates"` is enough.

---

## Summary

| Goal | Code |
|---|---|
| Only what each node changed | `graph.stream(inp, config, stream_mode="updates", version="v2")` → `chunk["data"] = {node: update}` |
| Full state after each node | `stream_mode="values"` → `chunk["data"] = full state` (input state comes first) |
| LLM tokens | `stream_mode="messages"` → `token, metadata = chunk["data"]` |
| Several at once | `stream_mode=["messages", "updates"]` → branch on `chunk["type"]` |
| Async version of any of the above | `async for chunk in graph.astream(...)` |
| Every internal event | `async for event in graph.astream_events(inp, config, version="v2")` → `event["event"]`, `event["data"]` |

## Key takeaways

- **`invoke`** waits for the end. **`stream`** (sync) and **`astream`** (async) send results while the graph runs.
- **`updates`** sends only **what each node returned**, labelled with the node name: the *diff*.
- **`values`** sends the **whole state** after each node: the *snapshot*. It also sends the input state first.
- With a checkpointer, `values` includes the **entire conversation history**, while `updates` includes only the new reply.
- Neither `updates` nor `values` streams **tokens**. For the typing effect, use **`stream_mode="messages"`**, which works even when the node calls `llm.invoke()`.
- Add **`version="v2"`** so every chunk has the same shape, `{"type", "ns", "data"}`.
- Use **`astream`** in web servers, so one slow LLM call doesn't hold up other users.
- **`astream_events(version="v2")`** shows every event (`on_chain_*`, `on_chat_model_*`, `on_tool_*`) with `event`, `name`, `data` and `metadata` keys. It is great for debugging.

**Sources** (read 2026-11-28): LangGraph docs, [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming); docstrings of `Pregel.stream`, `astream_events` and `stream_events` in `langgraph` 1.2.24; Groq [model deprecations](https://console.groq.com/docs/deprecations). Examples were run on langgraph 1.2.24 and langchain-core 1.8.5, with a fake chat model standing in for the LLM.

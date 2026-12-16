# ReAct Agent Architecture Implementation With LangGraph

> **Agentic RAG series.** Previous: [Traditional RAG Vs Agentic RAG](Traditional%20RAG%20Vs%20Agentic%20RAG.md). The ReAct concept and the hand-built ReAct graph are in [Agents And ReACT Agent Architecture](../Agents/Agents%20And%20ReACT%20Agent%20Architecture.md).

**Goal:** build **one ReAct agent** with `create_agent` that can answer from six sources and picks the right one for each question:

| Tool | Source | From |
|---|---|---|
| `agents_blog` | A blog post about autonomous agents (retriever) | Lecture 1 |
| `internal_tech_docs` | Internal architecture documents (retriever) | Lecture 2 |
| `research_notes` | Internal research notes (retriever) | Lecture 2 |
| `wikipedia_search` | Wikipedia | Lectures 1 and 2 |
| `arxiv_search` | arXiv papers | Lecture 2 |
| `tavily_search` | The web | **Added**, not in the lectures |

---

## 1. What changed since the lectures were recorded

The lecture code uses several APIs that are now deprecated, sunset or shut down. The code in this note uses current stable releases instead (checked 2026-12-10: `langgraph` 1.3.2, `langchain` 1.5.3, `langchain-core` 1.9.3, `langchain-openai` 1.8.8, `langchain-text-splitters` 1.2.0, `langchain-tavily` 0.2.18, `arxiv` 4.1.1, `wikipedia-api` 0.17.0).

| Lecture used | Problem | Used here instead |
|---|---|---|
| `from langgraph.prebuilt import create_react_agent` | Deprecated since LangGraph 1.0, and will be removed in 2.0 | `from langchain.agents import create_agent` |
| `WebBaseLoader`, `TextLoader`, `FAISS` from `langchain_community` | `langchain-community` was **sunset in May 2026**. Its repository was archived on 2026-06-19, and importing it prints a `DeprecationWarning` | `requests` + `BeautifulSoup` for web pages, `Path.read_text` for text files, and `InMemoryVectorStore` from `langchain-core`. The official LangChain RAG tutorial now uses the same approach |
| `WikipediaQueryRun` + `WikipediaAPIWrapper` | Part of `langchain_community`, and built on the `wikipedia` package, which was last released in 2014 | A small `@tool` around the maintained `wikipedia-api` package |
| `ArxivLoader(query).load()` | Part of `langchain_community`. It downloads **full PDFs** (up to 100 by default) and needs `pymupdf` | A small `@tool` around the `arxiv` package that returns titles and summaries |
| `Tool(name=..., description=..., func=...)` | Still works, but the LLM sees the argument as `__arg1` instead of a meaningful name | The `@tool` decorator, which shows the LLM `query` plus the description |
| `OpenAIEmbeddings()` with no model | The default is still the old `text-embedding-ada-002` | `OpenAIEmbeddings(model="text-embedding-3-small")` |
| An OpenAI chat model such as `gpt-4o-mini` or `gpt-5-mini` | `gpt-5`, `gpt-5-mini` and `gpt-5-nano` shut down on **2026-12-11**. The `gpt-4o` and `gpt-4.1` families shut down on 2027-01-14 | `openai:gpt-6.2-sol`, which OpenAI recommends for agents (see §5) |
| `builder.set_entry_point("node")` | Still works. It is the same as `add_edge(START, "node")` | `add_edge(START, "node")`, the style used in the other notes |

---

## 2. The idea: fixed pipeline vs ReAct agent

**A basic agentic RAG flow.** Every node does one fixed, independent job:

```mermaid
flowchart LR
    S([START]) --> R["retriever<br/>queries the vector store,<br/>returns context"]
    R --> G["responder<br/>LLM + context + prompt"]
    G --> E([END])
```

- **Retriever:** an interface to the vector store, where the document embeddings are stored. It returns the **context**.
- **Responder:** an LLM combines the context and a prompt to produce the output.
- **Nothing decides anything.** Every query follows the same path.

**A ReAct agent.** The whole job sits in **one node**. Inside that node, an LLM is bound to several tools, and the **LLM is the brain**: for each query it decides which tool to call next, or whether to answer.

```mermaid
flowchart LR
    S([START]) --> A
    subgraph A["react_agent node"]
        M["LLM (the brain)"] -- "tool call" --> T(("tools<br/>retrievers · Wikipedia · arXiv · web search"))
        T -- "tool result" --> M
    end
    A --> E([END])
```

This combination (LLM + tools + the loop between them) is the **ReAct agent**. It acts **autonomously**: the input query alone decides which tools run.

### The ReAct steps

**ReAct** (Reason + Act) is a framework in which an LLM reasons step by step and acts by calling tools, such as search, calculators or retrievers. That makes it a good fit for RAG.

| Step | What happens | In this note? |
|---|---|---|
| **Think** | The LLM reads the query and decides what it needs | Yes |
| **Retrieve / Act** | It calls a tool: a retriever, Wikipedia, search, etc. | Yes |
| **Observe** | The tool's result goes back to the LLM | Yes |
| **Reflect** | The LLM checks its own answer and improves it | No. This comes in a later lecture |
| **Final answer** | The LLM answers when it needs no more tools | Yes |

---

## 3. Setup

You need **Python 3.11 or newer**. LangChain 1.5 and LangGraph 1.3 no longer support 3.9 or 3.10.

```bash
uv add langgraph langchain langchain-openai langchain-text-splitters langchain-tavily \
       arxiv wikipedia-api requests beautifulsoup4 python-dotenv
# or: pip install -U <same packages>
```

`.env` file:

```
OPENAI_API_KEY=...
TAVILY_API_KEY=...      # for the web search tool
```

```python
from dotenv import load_dotenv
load_dotenv()      # loads every key in .env into os.environ
```

## 4. The data

The blog post is loaded from the web. The two internal document sets are text files kept by two teams (they could just as well be in a database):

| Source | Owner | Contents |
|---|---|---|
| [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) (Lilian Weng) | Public blog | Agent loops, planning, memory, tool use |
| `internal_docs.txt` | Engineering | Proprietary architecture and methods, e.g. transformer variants used in production |
| `research_notes.txt` | Research team | Experimental results and agent designs |

The lecture doesn't show the files' contents. To follow along, create small samples:

```python
from pathlib import Path

Path("internal_docs.txt").write_text(
    "Our production stack uses a distilled transformer variant with grouped-query attention.\n"
    "For long documents we use a sliding-window attention variant to cut memory use.\n",
    encoding="utf-8")
Path("research_notes.txt").write_text(
    "Experiment 12: a mixture-of-experts transformer variant beat the dense baseline by 3%.\n"
    "Agent design: a ReAct loop with a retriever tool reduced hallucinations in our tests.\n",
    encoding="utf-8")
```

## 5. The LLM and embeddings

```python
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings

llm = init_chat_model("openai:gpt-6.2-sol")    # any model that supports tool calling
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

- `init_chat_model("provider:model")` works for any provider, so changing models is a one-string change.
- `gpt-6.2-sol` is OpenAI's recommended model for everyday work and agents. For a cheaper option, use `openai:gpt-6-luna` ($0.10 input / $0.50 output per million tokens).
- **Tool calling on GPT-6.x models works only through OpenAI's Responses API.** `langchain-openai` 1.8.8 switches to it automatically when tools are bound, so you need no extra flag. Older versions need `use_responses_api=True`.

---

## 6. What a tool needs

To build tools for a RAG agent, you write **functions the LLM can call** as part of its reason-and-act loop. In a company you'll usually bind the LLM to a mix of tools:

- **Retriever tools:** one per document collection or vector store.
- **Built-in tools:** Wikipedia, web search, arXiv, SQL, calculators …
- **Custom functions:** your own code, such as an API call.

LangGraph uses LangChain's **tool abstraction**. Every tool needs three things:

| Part | Why |
|---|---|
| **Name** | How the LLM refers to the tool. OpenAI accepts only letters, digits, `_` and `-`. The lecture's `Rag Retriever` has a space: you can create the tool, but the API call fails |
| **Description** | **What the LLM reads to decide *when* to use the tool.** This is the most important part |
| **Callable function** | The code that runs. The lecture's rule was "one string in, one string out", which applies to the `Tool` class. With `@tool`, a function may take several typed arguments, such as `add(a: int, b: int)` |

### Ways to make a tool

| Way | Example | What the LLM sees as the argument |
|---|---|---|
| `Tool` class (lecture) | `Tool(name="rag_retriever", description="...", func=retriever_tool_func)` | `__arg1` (one string, no description) |
| `@tool` decorator (**used here**) | `@tool def wikipedia_search(query: str)`: the function name is the tool name, and the docstring is the description | `query`, with the type and the docstring |
| Built-in helper | `create_retriever_tool(retriever, "rag_retriever", "Search ...")` from `langchain_core.tools` | `query` |
| Prebuilt integration | `TavilySearch()` (§10) | Its own schema (`query`, `topic`, `time_range` …) |

## 7. Retriever tools: one generic function for every knowledge base

Every knowledge base needs the same steps: **load → split → embed and store → retriever → tool**. Instead of repeating them, write one function that takes documents and returns a ready-made tool. You then need **one line per knowledge base**.

```python
import requests
from pathlib import Path
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.tools import tool
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --- Loaders: turn a source into Documents ---
def load_web_page(url: str) -> list[Document]:
    """Download a web page and keep only its visible text (replaces WebBaseLoader)."""
    html = requests.get(url, headers={"User-Agent": "react-agent-notes/1.0"}, timeout=30).text
    text = BeautifulSoup(html, "html.parser").get_text(separator="\n", strip=True)
    return [Document(page_content=text, metadata={"source": url})]

def load_text_file(path: str) -> list[Document]:
    """Read a UTF-8 text file into a Document (replaces TextLoader)."""
    return [Document(page_content=Path(path).read_text(encoding="utf-8"), metadata={"source": path})]

# --- Generic factory: Documents → retriever tool ---
def make_retriever_tool(docs: list[Document], name: str, description: str, k: int = 4):
    chunks = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50).split_documents(docs)  # split
    vectorstore = InMemoryVectorStore.from_documents(chunks, embeddings)                            # embed + store
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})                                    # retriever

    @tool(name, description=description)                                                            # → tool
    def search(query: str) -> str:
        print(f"Using tool: {name}")                 # shows which tool the agent picked
        results = retriever.invoke(query)
        return "\n\n".join(doc.page_content for doc in results)   # join all chunks into one string

    return search
```

Create one tool per knowledge base:

```python
blog_tool = make_retriever_tool(
    load_web_page("https://lilianweng.github.io/posts/2023-06-23-agent/"),
    "agents_blog",
    "Search a blog post about LLM-powered autonomous agents: agent loops, planning, memory and tool use.",
)
internal_docs_tool = make_retriever_tool(
    load_text_file("internal_docs.txt"),
    "internal_tech_docs",
    "Search internal tech documents for proprietary architecture and methods.",
    k=3,
)
research_notes_tool = make_retriever_tool(
    load_text_file("research_notes.txt"),
    "research_notes",
    "Search internal research notes for experimental results and agent designs.",
    k=3,
)

blog_tool.invoke("What are autonomous agents?")     # the matching chunks, joined into one string
```

- Each call to the factory builds its **own** vector store and retriever. The inner `search` function **closes over** that retriever, so the three tools stay independent.
- `@tool(name, description=...)` takes the name and description from the arguments, which a factory needs. The lecture used `Tool(name=name, description=description, func=tool_func)` here. That still works, but the LLM then sees the argument as `__arg1` instead of `query`.
- `InMemoryVectorStore` replaces FAISS. It needs no extra package and is enough for a notebook. To keep the vectors on disk, use a maintained standalone package such as `langchain-chroma`.
- The lecture's first run failed with `TextLoader is not defined` because the import was missing. `load_text_file` needs no extra import.

## 8. Wikipedia tool

```python
import wikipediaapi

wiki = wikipediaapi.Wikipedia(user_agent="react-agent-notes/1.0", language="en")

@tool
def wikipedia_search(query: str) -> str:
    """Look up general knowledge on Wikipedia.

    Args:
        query: The topic or question to look up.
    """
    pages = wiki.search(query, limit=1).pages            # best match only
    if not pages:
        return "No Wikipedia page found."
    page = next(iter(pages.values()))
    return f"{page.title}: {page.summary[:500]}"          # max 500 chars
```

```python
wikipedia_search.invoke("autonomous agent")
# 'Autonomous agent: An autonomous agent is an artificial intelligence (AI) system that can perform complex tasks independently. ...'
```

- `user_agent` is **required**. Wikipedia asks every client to identify itself.
- When nothing is found, the tool returns a message instead of crashing. The LLM *observes* that message and can try another query.

## 9. arXiv tool

```python
import arxiv

@tool
def arxiv_search(query: str) -> str:
    """Search arXiv for research papers. Use for scientific or academic questions.

    Args:
        query: Topic keywords, or an exact title written as ti:"<title>".
    """
    client = arxiv.Client()
    papers = client.results(arxiv.Search(query=query, max_results=2))    # top 2 by relevance
    return "\n\n".join(
        f"Title: {p.title}\nPublished: {p.published.date()}\n"
        f"Authors: {', '.join(a.name for a in p.authors)}\nSummary: {p.summary[:500]}"
        for p in papers
    ) or "No results."
```

- This returns **titles and summaries**. The lecture's `ArxivLoader` downloaded full PDFs, which is slow and needs `pymupdf`.
- **Lesson from the lecture:** its first run answered *"could not access arXiv … Python package missing"*. LangChain integrations wrap third-party packages that you must install yourself (`uv add arxiv`). Note that the agent **didn't crash**. It observed the error and reported it.
- Results are sorted by **relevance**, not date. Sorting by newest (`sort_by=arxiv.SortCriterion.SubmittedDate`) returned unrelated papers in testing, and the lecture's run had the same problem with "recent" papers.

## 10. Web search tool (added, not in the lectures)

Wikipedia and arXiv can't answer questions about **current events**, and the internal documents only know what the company wrote. A web search tool fills that gap. Tavily is built for LLM agents and has an official LangChain package:

```python
from langchain_tavily import TavilySearch

web_search = TavilySearch(max_results=3)     # reads TAVILY_API_KEY; the LLM sees it as "tavily_search"
```

```python
web_search.invoke({"query": "latest LangGraph release"})
# {'query': ..., 'results': [{'title': ..., 'url': ..., 'content': ...}, ...], ...}
```

- Get a key at [tavily.com](https://tavily.com).
- The **LLM can set extra arguments** on each call, such as `topic` (`"general"`, `"news"`, `"finance"`), `time_range` (`"day"`, `"week"`, `"month"`, `"year"`) and `include_domains`. For "news this week" questions, it can narrow the search on its own.
- Don't use `TavilySearchResults` from `langchain_community`. It is deprecated.

**No API key?** The `ddgs` package (DuckDuckGo) needs no key, and you can wrap it the same way:

```python
from ddgs import DDGS     # uv add ddgs

@tool
def web_search_ddg(query: str) -> str:
    """Search the web for current events and recent information.

    Args:
        query: The search query.
    """
    results = DDGS().text(query, max_results=3)
    return "\n\n".join(f"{r['title']}\n{r['href']}\n{r['body']}" for r in results) or "No results."
```

It works, but its results are less consistent than Tavily's (in testing, some links came back as redirect paths), and it can be rate-limited.

---

## 11. Create the agent

All six tools go into **one** `create_agent` call:

```python
from langchain.agents import create_agent

tools = [blog_tool, internal_docs_tool, research_notes_tool, wikipedia_search, arxiv_search, web_search]

react_node = create_agent(
    model=llm,                      # the plain LLM: create_agent binds the tools itself
    tools=tools,
    system_prompt=(
        "You are a research assistant. Use the tools, and say which source each fact came from. "
        "Never put internal document content into web searches."
    ),
)
```

```python
from IPython.display import Image, display
display(Image(react_node.get_graph().draw_mermaid_png()))
```

```mermaid
flowchart TD
    S([__start__]) --> M[model]
    M -.-> T["tools<br/>agents_blog · internal_tech_docs · research_notes<br/>wikipedia_search · arxiv_search · tavily_search"]
    M -.-> E([__end__])
    T -.-> M
```

`create_agent` builds the **whole ReAct loop** in one call:

1. It binds the tools to the LLM (`llm.bind_tools(tools)`).
2. It adds a `model` node and a `tools` node (a `ToolNode`).
3. It adds a conditional edge from `model`: a tool call goes to `tools`, and anything else goes to the end.
4. It adds the loop edge `tools → model`, so the LLM *observes* every result.

This is the same graph you build by hand in [Agents And ReACT Agent Architecture §10](../Agents/Agents%20And%20ReACT%20Agent%20Architecture.md). The lectures used `create_react_agent(llm, tools)`. That function is deprecated, and `create_agent` replaces it. Note the renamed argument: `prompt=` is now `system_prompt=`.

You can add **any number of tools** to the list. The agent decides at run time which ones to call.

## 12. Put the agent inside your own `StateGraph`

`react_node` is a compiled graph, so it can be **one node** of a bigger graph (a *subgraph*). This is useful later, when you add nodes before or after it, for example a *reflect* node.

```python
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import AnyMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]    # add_messages appends instead of overwriting

builder = StateGraph(AgentState)
builder.add_node("react_agent", react_node)     # the whole ReAct agent is one node
builder.add_edge(START, "react_agent")
builder.add_edge("react_agent", END)
graph = builder.compile()

display(Image(graph.get_graph().draw_mermaid_png()))            # START → react_agent → END
display(Image(graph.get_graph(xray=True).draw_mermaid_png()))   # "opens" the node and shows model ⇄ tools
```

- The outer graph and the agent **share the `messages` key**. That's how the query goes in and the answer comes out.
- `xray=True` draws the inside of subgraph nodes.

## 13. Run it

```python
from langchain_core.messages import HumanMessage

def ask(question: str):
    result = graph.invoke({"messages": [HumanMessage(content=question)]},
                          config={"recursion_limit": 25})
    for m in result["messages"]:      # every step: human → AI tool calls → tool results → AI answer
        m.pretty_print()
    return result["messages"][-1].content
```

**Question 1 (lecture 1): the blog and Wikipedia**

```python
ask("What is an agent loop and how does Wikipedia describe autonomous agents?")
```

| # | Message | Content |
|---|---|---|
| 1 | Human | the question |
| 2 | AI | tool call `agents_blog("agent loop")`, because the blog covers this |
| 3 | Tool | chunks from the blog |
| 4 | AI | tool call `wikipedia_search("autonomous agent")`, because the question names Wikipedia |
| 5 | Tool | the Wikipedia summary |
| 6 | AI | the final answer: the first part comes from the blog, the second from Wikipedia |

The model may also request both tools **in one turn** (parallel tool calls). Either way, the **LLM decided** which tool answers which part of the question.

**Question 2 (lecture 2): internal notes and arXiv**

```python
ask("What do our internal research notes say about transformer variants, "
    "and what does arXiv suggest recently?")
```

The agent calls `research_notes` for the first half and `arxiv_search` for the second, then writes one answer that keeps the two sources apart. The factory's `print` shows `Using tool: research_notes`.

**Question 3 (new): internal notes and the web**

```python
ask("What agent designs do our research notes describe, "
    "and what is the latest news about AI agents this week?")
```

This should go to `research_notes` and to `tavily_search` (with `topic="news"`, `time_range="week"`).

`recursion_limit` caps the loop, counting one step per node run. In LangGraph 1.3 the default is **10,007 steps**, far too many LLM calls for an agent like this, so always set your own. If the limit is reached, the run raises `GraphRecursionError`.

### Which tool for which question

The LLM picks tools **only from their names and descriptions**. Expect this routing:

| Question | Tool the LLM should pick |
|---|---|
| "What is task decomposition in LLM agents?" | `agents_blog` |
| "What production architecture do we use?" | `internal_tech_docs` |
| "What did experiment 12 show?" | `research_notes` |
| "How does Wikipedia describe autonomous agents?" | `wikipedia_search` |
| "Find papers on mixture-of-experts transformers" | `arxiv_search` |
| "What happened in AI news this week?" | `tavily_search` |
| "What is 2 + 2?" | No tool. It answers directly |

If the agent picks the wrong tool, **fix the description** first. Make descriptions specific and non-overlapping, and say what each tool is *not* for.

---

## Practical tips

- **Descriptions are routing rules.** Three retrievers with vague descriptions such as "search documents" will be mixed up. Name the owner, the content and the kind of question each one answers.
- **Watch what goes into web searches.** The LLM writes the search query itself, and that query goes to an outside service. The system prompt in §11 tells it not to put internal content into web searches.
- **Always set `recursion_limit`.** Each model → tools round trip uses two steps, and a confused model can keep calling tools for a long time.
- **Debug with `pretty_print()`** or LangSmith tracing (see [Debugging with LangSmith Studio](../Agents/Debugging%20with%20LangSmith%20Studio.md)). The tool-call messages show exactly which tool ran with which arguments.
- **When to build the graph by hand:** `create_agent` covers the standard loop. For extra steps such as a reflect node, grading retrieved documents or human approval, build the graph yourself or add nodes around the agent node, as in §12.

---

## Summary

| Step | What | Code |
|---|---|---|
| 1 | Load sources as Documents | `load_web_page(url)`, `load_text_file(path)` |
| 2 | Documents → retriever tool | `make_retriever_tool(docs, name, description)`: split → `InMemoryVectorStore` → retriever → `@tool` |
| 3 | Built-in knowledge tools | `wikipedia_search`, `arxiv_search` (small `@tool` wrappers) |
| 4 | Web search | `TavilySearch(max_results=3)` |
| 5 | **One ReAct agent with all tools** | `create_agent(model=llm, tools=tools, system_prompt=...)` |
| 6 | Agent as one node | `builder.add_node("react_agent", react_node)` in a `StateGraph` with `messages` + `add_messages` |
| 7 | Run | `graph.invoke({"messages": [HumanMessage(...)]}, config={"recursion_limit": 25})` |

## Key takeaways

- **ReAct = the LLM is the brain.** It's bound to tools, and for each query it decides which tool to call (think → act → observe → … → final answer). *Reflect* comes later.
- **A fixed pipeline** (retriever → responder) always does the same thing. **A ReAct agent** chooses its path at run time.
- **Every tool = name + description + function.** The description is what the LLM uses to choose.
- **A generic retriever-tool factory** turns any document set into a tool in one line. Use it for one tool per knowledge source.
- `create_agent` builds the whole model ⇄ tools loop, and the result can be **one node inside your own `StateGraph`**.
- **Web search** covers what the internal docs, Wikipedia and arXiv can't: recent events.

---

## Other ways to build agentic RAG

The agent in this note is agentic RAG in its simplest form, a **retrieval agent**. The LLM decides whether to retrieve at all, which knowledge base to search, and whether to search again after reading the results. That passes the test from [Traditional RAG Vs Agentic RAG §7](Traditional%20RAG%20Vs%20Agentic%20RAG.md): the LLM changes the path the graph takes.

What `create_agent` doesn't do is **guarantee** a checking step. Nothing forces the agent to grade whether the retrieved chunks are relevant, rewrite a poor query, or check its answer against the sources. A good model often does some of this on its own, but it can also skip it.

### The options

| # | Approach | How it works | Use it when |
|---|---|---|---|
| 1 | **`create_agent`** (this note) | The prebuilt loop: the model calls tools, observes the results, repeats | You want the standard loop, which covers most cases |
| 2 | **`create_agent` + middleware** | The same agent, plus hooks that run before or after each model call or tool call | You need a rule around the loop, such as a cap on tool calls, without building a graph |
| 3 | **Hand-built LangGraph graph** | You write the nodes and edges yourself: `StateGraph`, `ToolNode`, conditional edges | You need steps the LLM can't skip, e.g. retrieve → **grade documents** → relevant? generate : **rewrite the query** and retry. This is the graph in [Traditional RAG Vs Agentic RAG §6](Traditional%20RAG%20Vs%20Agentic%20RAG.md), and the base for CRAG, Self-RAG and Adaptive-RAG below |
| 4 | **Router** | One LLM call classifies the question and sends it to one retriever, with no loop | Clear-cut sources and simple questions. It is cheaper and more predictable, but strictly a workflow rather than an agent (see [Introduction To Router In LangGraph](../LangGraph/Introduction%20To%20Router%20In%20LangGraph.md)) |
| 5 | **Multi-agent (supervisor)** | A main agent calls one specialist RAG agent per domain as if it were a tool | Many sources, or separate teams that each own a knowledge base |
| 6 | **Deep agents** (`create_deep_agent` from the `deepagents` package) | A heavier prebuilt agent from LangChain with a built-in filesystem, context management, sub-agents and long-term memory. LangChain's current RAG tutorial uses it | Long research tasks with many retrieval steps |
| 7 | **No framework** | Your own loop over the model provider's tool-calling API | You want no dependencies, or full control |

**Approach 2 in practice.** Middleware adds rules without changing the graph:

```python
from langchain.agents.middleware import ToolCallLimitMiddleware

react_node = create_agent(
    model=llm,
    tools=tools,
    middleware=[ToolCallLimitMiddleware(run_limit=5, exit_behavior="end")],   # at most 5 tool calls per run
)
```

When the limit is reached, the run ends with the message "Tool call limit reached". Other built-in middleware includes `ModelCallLimitMiddleware`, `HumanInTheLoopMiddleware`, `SummarizationMiddleware` and `PIIMiddleware`. To write your own, use the hooks `before_model`, `after_model`, `wrap_model_call` and `wrap_tool_call`.

**Which to start with:** `create_agent`. Add middleware for rules around the loop. Switch to a hand-built graph when a step must **always** happen, such as "grade the documents before answering". The switch is small: `create_agent` builds the same model ⇄ tools loop you built by hand in [Agents And ReACT Agent Architecture §10](../Agents/Agents%20And%20ReACT%20Agent%20Architecture.md).

### Named designs from research: CRAG, Self-RAG, Adaptive-RAG

Three published designs are common starting points for a hand-built graph (approach 3).

**One thing to know first:** all three papers make their decisions with **small trained models**. When you build them in LangGraph, you normally use a **prompted LLM** in that role instead. That is easier, but it isn't what the papers tested. The CRAG paper found that GPT-3.5, prompted to judge relevance, was less accurate than its fine-tuned evaluator (58–65% vs 84% on PopQA). Current models may do better, so test your grader on your own questions.

| | CRAG | Self-RAG | Adaptive-RAG |
|---|---|---|---|
| **Problem it fixes** | Retrieval returns wrong documents | Retrieving when it isn't needed, and answers the sources don't back up | Using one fixed strategy for easy and hard questions alike |
| **What decides** | A fine-tuned evaluator (T5-large, 0.77B) scores each retrieved document | The generator itself, fine-tuned (Llama 2 7B/13B) to write "reflection tokens" | A trained classifier (T5-large) labels the question's complexity before anything runs |
| **Flow** | Retrieve → grade → one of three actions → generate, in a single pass | Per sentence: retrieve? → one candidate per passage → critique → keep the best | Classify → no retrieval / one retrieval / multi-step retrieval |
| **Paper** | Yan et al., 2024 | Asai et al., 2023 | Jeong et al., 2024 |

#### CRAG (Corrective RAG)

```mermaid
flowchart LR
    Q([question]) --> R[retrieve] --> E{"evaluator<br/>scores each doc"}
    E -- "Correct: at least one doc<br/>above the upper threshold" --> K[refine the docs]
    E -- "Incorrect: every doc<br/>below the lower threshold" --> W["rewrite as keywords<br/>→ web search → refine"]
    E -- "Ambiguous: in between" --> B[both, combined]
    K --> G[generate]
    W --> G
    B --> G
```

- **Refine:** split each document into strips of a few sentences, score each strip with the evaluator, drop the irrelevant ones, and join the rest in order.
- **Incorrect:** the retrieved documents are thrown away. The question is rewritten into search keywords (by ChatGPT in the paper) and sent to a web search API, preferring Wikipedia pages.
- **Ambiguous** matters: in early experiments with only Correct and Incorrect, results depended heavily on the evaluator being right.
- It is **one pass** with no retry loop, and it works with any generator LLM. Only the evaluator is trained.
- **In this note's terms:** `tavily_search` would be the fallback. A simple two-branch LangGraph version is `retrieve → grade_documents → (relevant? generate : rewrite_query → web_search → generate)`.

#### Self-RAG

The model is fine-tuned to write special **reflection tokens** as it answers:

| Token | Question it answers | Values |
|---|---|---|
| `Retrieve` | Do I need to retrieve for the next sentence? | yes / no / continue (keep using the current evidence) |
| `IsRel` | Is this passage relevant? | relevant / irrelevant |
| `IsSup` | Is my sentence supported by the passage? | fully / partially / no support |
| `IsUse` | Is the whole answer useful? | 1–5 |

- It works **one sentence at a time**. When it retrieves, it writes one candidate sentence per passage, in parallel, scores each candidate with `IsRel`, `IsSup` and `IsUse`, and keeps the best (beam search). It doesn't rewrite the query and retry.
- The weights of the three scores can be changed at run time without retraining. In their tests, a higher `IsSup` weight gave more precise citations but less fluent text.
- **Training:** GPT-4 labeled examples, a critic model was trained on those labels, the critic inserted tokens into about 150k training examples, and the generator was trained on the result. No critic runs at answer time.
- **In LangGraph** you can't add new tokens to an API model. Instead, ask a prompted LLM the same questions as separate grading nodes (are the documents relevant? is the answer grounded in them? does it answer the question?) and loop back on a "no". That loop is an adaptation: the paper ranks candidates rather than retrying.

#### Adaptive-RAG

```mermaid
flowchart LR
    Q([question]) --> C{"classifier:<br/>how complex?"}
    C -- "A: simple" --> L[LLM answers alone]
    C -- "B: moderate" --> S[retrieve once → LLM]
    C -- "C: complex" --> M["multi-step: retrieve → reason →<br/>retrieve again … → answer"]
```

- **The classifier** is a small model. T5-large was used, and a 60M version did nearly as well. Its training labels were collected automatically: a training question is labeled with the simplest strategy that answered it correctly. Questions no strategy answered get B if they come from a single-hop dataset and C if from a multi-hop one.
- **Results:** more accurate than the other adaptive methods tested. Compared with running the multi-step strategy on every question, accuracy (F1) was within about 2 points, in roughly half the time or less. The multi-step strategy was IRCoT, which interleaves chain-of-thought reasoning with retrieval.
- **The weak spot is the classifier:** simple (A) questions were often misclassified as B (47%) or C (22%). With a perfect classifier, results were better on both accuracy and speed.
- **In this note's terms:** it's a router (approach 4) in front of three strategies, and the "C" branch could be the `create_agent` from §11.

*Papers read in full on 2026-12-16. The middleware example was tested on `langchain` 1.7.0 with a scripted model: after the limit, the run ended with "Tool call limit reached".*

---

> **How this code was checked (2026-12-10):** I installed the current packages on Python 3.12 and ran the code with `DeprecationWarning` treated as an error. No warnings were raised. Live runs: the blog loader (about 43,500 characters of text), `wikipedia_search`, `arxiv_search` and the `ddgs` web search. The vector stores used a fake embedding model and the agent a scripted stand-in for the LLM, since there are no OpenAI or Tavily keys here. The single agent with all six tools took the expected paths (Human → AI tool calls → Tool results → AI answer). The factory tools showed the argument `query` (the `Tool` class showed `__arg1`), `xray=True` drew the subgraph, and `recursion_limit` raised `GraphRecursionError`. I confirmed that `init_chat_model("openai:gpt-6.2-sol")` switches to the Responses API when tools are bound. Real OpenAI and Tavily calls were not run.

**Sources** (read 2026-12-10):
- LangChain docs, [LangGraph v1 migration guide](https://docs.langchain.com/oss/python/migrate/langgraph-v1) (`create_react_agent` → `create_agent`)
- LangChain docs, [Build a RAG agent](https://docs.langchain.com/oss/python/langchain/rag) (`InMemoryVectorStore`, `requests` loading)
- langchain-community, [sunset announcement, issue #674](https://github.com/langchain-ai/langchain-community/issues/674)
- OpenAI, [Deprecations](https://developers.openai.com/api/docs/deprecations), [Models](https://developers.openai.com/api/docs/models), [Changelog](https://developers.openai.com/api/docs/changelog)
- Tavily, [LangChain integration](https://docs.tavily.com/documentation/integrations/langchain)
- Lilian Weng, [LLM Powered Autonomous Agents](https://lilianweng.github.io/posts/2023-06-23-agent/) (the blog knowledge base)
- Yan et al., [Corrective Retrieval Augmented Generation](https://arxiv.org/abs/2401.15884) (2024)
- Asai et al., [Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection](https://arxiv.org/abs/2310.11511) (2023)
- Jeong et al., [Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large Language Models through Question Complexity](https://arxiv.org/abs/2403.14403) (2024)
- LangChain, [Deep Agents overview](https://docs.langchain.com/oss/python/deepagents/overview)

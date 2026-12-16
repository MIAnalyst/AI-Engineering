# Traditional RAG vs Agentic RAG

> Part of the Agentic AI bootcamp (LangGraph series). Earlier lectures covered LangGraph workflow types, human-in-the-loop feedback, and debugging with LangGraph Studio. This lecture starts the "types of RAG" series. **Agentic RAG** is the first type.

---

## 1. Definition

**Agentic RAG** (Retrieval-Augmented Generation) is a framework that **enhances traditional RAG by incorporating intelligent agents**.

- **Goal:** handle complex tasks and **make decisions dynamically**.
- **Core idea:** use an agent to figure out *how* to retrieve the most relevant information, and only then use that information to answer the user's question.
- **Retrieval agents** are useful when we need to decide *whether* to retrieve from an index at all.
- **To build one:** give an LLM access to a **retriever tool**. The retriever tool is just a tool wrapped around a vector database.

---

## 2. Traditional RAG: how it works

Build it up in three steps.

### Step 1: Plain GenAI app (no RAG)

```
User ──Query──► (Query + Prompt) ──► LLM ──► Response
```

- The query is combined with a **prompt**, which tells the LLM how to behave.
- The LLM generates the response.

### Step 2: Add a vector DB, which gives you RAG

Add a **vector database** holding extra knowledge as embeddings. Examples of vector stores are Astra DB and MongoDB. In the lecture it holds **company policy information**.

```mermaid
flowchart LR
    U([User]) -- Query --> V[(Vector DB<br/>Company policy info)]
    V -- Context --> P[Query + Context + Prompt]
    U -. Query .-> P
    P --> L[LLM]
    L --> O([Response])
```

Flow:

1. The user asks, for example, *"What is the holiday policy?"*
2. The query goes to the vector DB, which does a similarity match and returns the relevant **context**.
3. The context, query and prompt are combined and sent to the LLM.
4. The LLM generates the output and returns it to the user.

### Key observation

> In traditional RAG the LLM is used **only once**, and only to **generate the final response**. Retrieval is a fixed, hard-wired step. The system never decides anything.

---

## 3. Where traditional RAG falls short: multiple knowledge sources

Real companies don't put everything in one vector DB. They **split data by domain** to get more accurate answers:

| Vector DB | Contents |
|---|---|
| DB 1 | Company policy |
| DB 2 | Legal documents and policy |

Problems for a fixed pipeline:

- Which DB should a given query go to?
- What if the query matches **none** of them? For example, *"Who won the recent World Cup final?"*

A fixed pipeline cannot make these routing decisions. An **LLM-powered agent** can.

---

## 4. Agentic RAG: the fix

Agentic RAG (Retrieval-Augmented Generation) is a framework that enhances traditional RAG systems by incorporating intelligent agents to handle complex tasks and make decisions dynamically.

Use an agent to figure out how to retrieve the most relevant information before using the retrieved information to answer the user's question.

Retrieval Agents are useful when we want to make decisions about whether to retrieve from an index.

To implement a retrieval agent, we simply need to give an LLM access to a retriever tool.

Replace the single-use LLM with an **Agent (LLM)** that sits in front of the databases and **decides the route**.

```mermaid
flowchart TD
    U([User Query]) --> A{{"Agent (LLM)<br/>decides route"}}
    A -- company policy question --> DB1[(DB 1<br/>Company Policy)]
    A -- legal question --> DB2[(DB 2<br/>Legal Docs and Policy)]
    A -- irrelevant question --> F[FAIL route<br/>'I don't know the answer']
    DB1 -- context --> L[LLM + Prompt]
    DB2 -- context --> L
    L --> O([Generated Response])
```

How it behaves:

1. The agent reads the query.
2. It routes to the right DB (policy or legal), and the DB returns the context.
3. Context + prompt go to the LLM, which generates the answer.
4. If the query is out of scope, the agent takes the **FAIL route** and replies *"The agent does not know the answer."* This keeps the assistant from handling queries it wasn't built for.

The route set is open-ended, so you can add more DBs or routes.

---

## 5. Side-by-side comparison

| Aspect | Traditional RAG | Agentic RAG |
|---|---|---|
| LLM role | Generates the final answer only (used once) | Acts as an agent that **decides** and also generates |
| Retrieval | Fixed, always happens, single source | Dynamic: **whether** to retrieve and **from where** |
| Multiple DBs | Not handled (or hard-coded) | Agent routes the query to the right DB |
| Out-of-scope queries | Still retrieves and may answer badly | Can **fail gracefully** or end |
| Retry / refine | None | Can loop back, for example rewrite the query and try again |
| Complexity | Low | Higher, but more accurate and flexible |

---

## 6. The LangGraph workflow (from the docs)

Retrieval agent as a graph with **nodes** and **conditional edges**:

```mermaid
flowchart TD
    S([__start__]) --> A["Agent (node)<br/>decides whether to call a tool"]
    A -- "should retrieve? yes" --> T["Tool / Retrieve (node)<br/>calls retriever tool"]
    A -- "no" --> E([__end__])
    T --> C{"Check relevance<br/>(conditional edge)"}
    C -- yes --> G["Generate (node)"]
    C -- no --> R["Rewrite (node)<br/>re-write the query"]
    R --> A
    G --> E
```

| Component | Type | Purpose |
|---|---|---|
| **Agent** | Node | Decides whether to make a function (tool) call to retrieve documents |
| **Should retrieve?** | Conditional edge | Yes continues to the tool, no ends |
| **Tool (retrieve)** | Node | Calls the retriever tool and gets documents |
| **Check relevance** | Conditional edge | An LLM judges Yes/No whether the documents are relevant |
| **Rewrite** | Node | If the documents are irrelevant, rewrites the question and goes back to the agent |
| **Generate** | Node | Produces the final answer from the relevant context |

**Loop:** the process can repeat (agent → retrieve → check → rewrite → agent) until the relevance condition is satisfied.

### Worked example: "What is LangGraph?"

Two vector DBs:

- **DB1:** LangGraph blogs
- **DB2:** LangChain blogs

1. The **Agent (LLM)** receives *"What is LangGraph?"*
2. It routes to **DB1**, since LangGraph blogs are the relevant source.
3. DB1 returns **context**.
4. An LLM grades the context with **Yes/No** (is it relevant?).
   - **Yes:** go to **Generate**, then **End**.
   - **No:** go to **Rewrite** (the query is rewritten by an AI agent) and back to the **Agent** to try again.
5. If the agent decides no retrieval is needed, it goes straight to **End**.

---

## 7. Is it really "agentic"? Pipeline vs agent

The number of databases doesn't decide this. **Who controls the flow** does. A single vector DB with an LLM-driven rewrite or fail route can still be agentic.

**Agentic:** the LLM decides what happens next at runtime. Examples:

- It decides whether to retrieve at all, or to go straight to the fail/end route.
- It grades the retrieved documents, and if they're irrelevant it rewrites the query and loops back to try again.
- It chooses between the retriever tool and other tools.

**Not agentic (enhanced pipeline):** the steps run in the same fixed order every time, for example rewrite → retrieve → generate. The LLM helps, but it makes no decision. This is traditional RAG with query transformation, a workflow rather than an agent.

**Fail route caveat:** it is agentic only if the **LLM chooses** it, for example by judging the query out of scope. A hard-coded rule, such as a similarity score below a threshold, is still a pipeline.

**Quick test:** can the LLM change the path the graph takes? If yes, it's agentic. If the path is always the same, it's a pipeline.

It's a spectrum. A one-shot rewrite sits near the pipeline end. A grade → rewrite → retry loop sits near the agentic end. That loop is exactly the single-retriever LangGraph diagram in section 6.

---

## 8. Key takeaways

- **Traditional RAG:** retrieve, augment and generate in a fixed sequence, with the LLM used once at the end.
- **Agentic RAG:** the LLM becomes a **decision-maker**. It chooses *whether* to retrieve, *which* source to use, whether the result is *good enough*, and whether to *rewrite and retry*.
- **Retrieval agent = LLM + retriever tool**, wired as a graph in LangGraph.
- Routing across multiple DBs and a **fail/end route** for out-of-scope queries are the main practical wins.
- Next lecture: hands-on implementation of Agentic RAG with LangGraph.

---

## Quick glossary

- **Vector DB:** stores text as embeddings and returns similar content for a query.
- **Context:** the retrieved text passed to the LLM along with the prompt.
- **Agent:** an LLM that can decide and act (call tools, route, end).
- **Retriever tool:** a tool that queries a vector DB, so the agent can call it.
- **Conditional edge:** a graph edge that picks the next node based on a decision.

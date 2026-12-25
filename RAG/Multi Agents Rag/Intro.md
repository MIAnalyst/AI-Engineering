# Multi-Agent RAG: Introduction

> **Multi-Agent RAG series, intro.** It follows the Autonomous RAG series ([Autonomous RAG](../Autonomous%20Rag/Autonomous%20RAG.md), [Self-Reflection](../Autonomous%20Rag/Self%20Reflection%20%26%20Iterative%20Retrival.md)). Each architecture in §3 gets its own note, starting with [Multi-Agent Network with RAG](Multi%20Agents%20Network%20With%20RAG.md).

**Goal:** understand what a multi-agent system is, when it's worth the extra cost, and which architectures you can choose from.

---

## 1. From one agent to many

The earlier series covered the building blocks of one smart RAG system: **Chain of Thought**, the **ReAct agent architecture**, **self-reflection**, and **query planning and decomposition**. Put together, they give an **autonomous RAG** system built around **one agent**.

A **ReAct agent** is an LLM (the "brain") bound to any number of tools: a retriever, a custom function, Wikipedia, web search. For each query it decides which tool to call, reads the result, and repeats until it's satisfied and ends.

```mermaid
flowchart LR
    Q([query]) --> L["LLM<br/>(the brain)"]
    L -- "tool call" --> T["tools<br/>retriever · web search · custom"]
    T -- "result" --> L
    L -- "satisfied" --> E([END])
```

A **multi-agent system** has **several agents** working on one task. Each agent:

- has its **own prompt and tools**, and runs its **own agent loop**: ReAct, plan-and-execute, reflection or a custom graph (the agents in [Multi-Agent Network with RAG](Multi%20Agents%20Network%20With%20RAG.md) use ReAct);
- does **its own part** of the work, independently of the others;
- **shares some state** with the others (for example, a shared message history), so they can build on each other's results.

```mermaid
flowchart LR
    A1["Agent 1<br/>own prompt + tools"] <--> A2["Agent 2<br/>own prompt + tools"]
    A1 <--> A3["Agent 3<br/>own prompt + tools"]
    A2 <--> A3
    A1 & A2 & A3 -.-> C([complex task solved])
```

**What counts as an agent.** An agent is an LLM whose output **decides what runs next**: which tool to call, which colleague to hand over to, or whether to stop. A role-prompted LLM call ("You are a writer") that always runs at the same point in a fixed pipeline is a **workflow step**, not an agent, even if it's called a "Writer Agent". The difference is **who controls the path**: in a workflow, your code does; with agents, the model does.

---

## 2. When is multi-agent worth it?

A single agent works well with **a handful of tools in one domain**. It starts to struggle when:

| Problem | What you see | How a multi-agent system helps |
|---|---|---|
| **Too many tools** | The agent picks the wrong tool, or misses the right one | Each agent gets only the few tools of its domain |
| **Too much specialized knowledge** | One huge prompt with rules for every domain, and a context window full of unrelated tool results | Each agent gets a short prompt for its domain and only the context it needs |
| **Separate teams** | Many people editing the same prompt and tool list | Each team owns and ships its own agent |
| **Independent subtasks** | Slow sequential searches | Several agents work on different parts in parallel |

This is **divide and conquer**: create a specialist agent for each domain and route each part of the task to the right expert. The LangChain docs sum up the reasons as **context management, distributed development and parallelization**.

**The cost is real, so don't start with several agents:**

- **More calls and tokens.** <u>Anthropic measured that agents use about **4×** the tokens of a chat, and multi-agent systems about **15×**</u>. It pays off for valuable tasks that split into independent parts, need more information than one context window holds, or use many complex tools. <u><span style="color:#e5534b">It's a poor fit when every agent needs the same context or the agents depend heavily on each other</span></u><span style="color:#e5534b">.</span>
- **The LangChain docs say it directly:** *"not every complex task requires this approach—a single agent with the right (sometimes dynamic) tools and prompt can often achieve similar results."*
- **In practice, most systems don't need it.** A 2026 study of 443 open-source LangGraph systems found that **67%** were fixed workflows or single agents, and **41%** of those describing their architecture claimed more agents than their code had.

**<mark style="background-color:#ffe433">Rule of thumb:</mark>** <mark style="background-color:#ffe433">start with one agent. Split it only when you see one of the problems in the table above.</mark>

---

## 3. Multi-agent architectures

There are several ways to connect agents. They differ in **who decides which agent works next**:

| Architecture | Who decides who works next | Other names |
|---|---|---|
| **Network** (see [Multi-Agent Network with RAG](Multi%20Agents%20Network%20With%20RAG.md)) | **Each agent**, by handing the task to any colleague | Handoffs between agents, swarm, peer-to-peer |
| **Supervisor** | **One main agent** that calls the other agents like tools and collects their results | Subagents, orchestrator–workers |
| **Hierarchical** | Supervisors that manage other supervisors (teams of teams) | Nested subagents |
| **Router** | **One routing step** that classifies the question and sends it to one or more agents, often in parallel, then merges the answers | |
| **Custom workflow** | **Your code**: a LangGraph graph that mixes fixed steps and agent nodes | |

The current LangChain docs call these **subagents** (a supervisor; nesting supervisors gives a hierarchy), **handoffs** (the network), **router** and **custom workflow**. They also list **skills**, where a *single* agent loads specialized prompts and knowledge on demand.

```mermaid
flowchart LR
    subgraph N["Network: agents hand off to each other"]
        direction LR
        n1[agent A] <--> n2[agent B]
        n1 <--> n3[agent C]
        n2 <--> n3
    end
    subgraph S["Supervisor: one agent delegates"]
        direction TB
        s0[supervisor] --> s1[agent A]
        s0 --> s2[agent B]
        s0 --> s3[agent C]
    end
```

**How they compare** (from the LangChain docs' example of comparing three programming languages, each with ~2K tokens of docs):

| Architecture | Model calls | Tokens | Why |
|---|---|---|---|
| Network (handoffs) | 7+ | ~14K+ | Agents work **one after another**, and the shared history grows with each handoff |
| Supervisor (subagents) | 5 | ~9K | Subagents run in **parallel**, each in its own clean context |
| Router | 5 | ~9K | One routing call, then agents in parallel |

In practice, the network is the **rarest** shape: in the 443-system study above, only **1** system was peer-to-peer, and most multi-agent systems used a central coordinator (42 hierarchical and 21 supervisor out of 93). The network fits best when the parts of a question **depend on each other** and must be handled **in sequence**: the first agent's findings tell the next agent what to look for. The network is built in [Multi-Agent Network with RAG](Multi%20Agents%20Network%20With%20RAG.md). Supervisor and hierarchical agents come in later lectures.

---

## Key takeaways

- **A multi-agent system = several agents, each with its own prompt, tools and agent loop** (ReAct, plan-and-execute, reflection or a custom graph; agents in one system can differ), sharing state to solve one task. An agent is an LLM that **decides what runs next**. A role-prompted step in a fixed pipeline is not an agent.
- **It's divide and conquer:** a specialist per domain keeps each agent's tools and context small. It costs many more calls and tokens, so start with one agent and split only when needed.
- **Architectures differ in who chooses the next agent:** each agent (network), one main agent (supervisor, hierarchical), a routing step (router), or your code (custom workflow).

**Sources** (read 2026-12-24):
- LangChain docs: [Multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent), [Router](https://docs.langchain.com/oss/python/langchain/multi-agent/router), [Handoffs](https://docs.langchain.com/oss/python/langchain/multi-agent/handoffs)
- Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025)
- Mastouri, Ksontini and Barrak, [Are They Really Multi-Agent? Architectures, Claims, and Containers in LangGraph Systems](https://arxiv.org/abs/2612.05071) (2026; full text read, v1)

**Further reading on the pattern names** (found 2026-12-25, not yet read in full):
- LangChain docs, the other pattern pages: [Subagents](https://docs.langchain.com/oss/python/langchain/multi-agent/subagents), [Skills](https://docs.langchain.com/oss/python/langchain/multi-agent/skills), [Custom workflow](https://docs.langchain.com/oss/python/langchain/multi-agent/custom-workflow)
- OpenAI, [A practical guide to building agents](https://openai.com/business/guides-and-resources/a-practical-guide-to-building-ai-agents/) (2025): the **manager** and **decentralized** (handoff) patterns
- Anthropic, [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) (2024): workflows vs agents; prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer
- Microsoft, [AI agent orchestration patterns](https://learn.microsoft.com/en-us/azure/architecture/ai-ml/guide/ai-agent-design-patterns) (Azure Architecture Center): sequential, concurrent, group chat, handoff, magentic
- Singh et al., [Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG](https://arxiv.org/abs/2501.09136) (2025): single-agent, multi-agent and hierarchical agentic RAG
- [LLM-Based Multi-Agent Orchestration: A Survey of Frameworks, Communication Protocols, and Emerging Patterns](https://www.mdpi.com/1999-5903/18/6/326) (*Future Internet*, 2026): centralized, decentralized, hierarchical and dynamic

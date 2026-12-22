# Autonomous RAG

> **Autonomous RAG series: the capstone.** This lecture puts together everything from the earlier lectures in the series: [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md), [Chain of Thought](Chain%20OF%20Thoughts.md), [Query Planning and Decomposition](Query%20Planning%20And%20Decomposition.md), [Self-Reflection & Iterative Retrieval](Self%20Reflection%20%26%20Iterative%20Retrival.md) and [Answer Synthesis from Multiple Sources](Answer%20synthesis%20From%20Multiple%20sources.md). It builds no code of its own. Instead, it sets building the complete workflow as an **assignment**. §6 maps each stage of that workflow to the code we already have in those notes.

**Goal:** know what autonomous RAG means (in the Autonomous RAG lecture and in the Auto-RAG paper), what its components are, how they fit into one workflow, and how it differs from agentic RAG (a common interview question).

---

## 1. What is autonomous RAG?

**Autonomous RAG** is a Retrieval-Augmented Generation system where the LLM (or agent) can **reason, plan, act, reflect and improve on its own**, without a human controlling each step.

That is why the series covered the techniques one at a time first: in the Autonomous RAG lecture, an autonomous RAG system is those techniques **wired together into one workflow**. It combines:

| Capability | Technique from the series | What it adds |
|---|---|---|
| 🧠 **Agentic reasoning** | [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md) + [Chain of Thought](Chain%20OF%20Thoughts.md) | The LLM thinks step by step and decides its next action (Reason → Act → Observe) |
| 🧭 **Planning** | [Query Planning and Decomposition](Query%20Planning%20And%20Decomposition.md) | Splits a complex question into sub-questions before any retrieval |
| 🛠️ **Dynamic tool selection** | [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md) §11 | The LLM picks which source to search: vector DB, Wikipedia, arXiv, web, APIs |
| 📚 **Multi-source retrieval** | [Answer Synthesis](Answer%20synthesis%20From%20Multiple%20sources.md) | Gathers context from several sources and merges it into one cited answer |
| 🔁 **Self-reflection & self-correction** | [Self-Reflection & Iterative Retrieval](Self%20Reflection%20%26%20Iterative%20Retrival.md) | Checks the context and the answer, and retries when they fall short |

**What "on its own" means in practice.** At run time, no human picks the sub-questions, chooses the tools, or decides when the answer is good enough. The LLM makes those decisions. The **developer still designs the workflow**: which stages exist, where the loops go, and how many retries are allowed (§5).

### Three meanings of "autonomous RAG"

The term is used in three ways, so check which one a source means:

| Use | What "autonomous" means | Example |
|---|---|---|
| **Research: Auto-RAG** | The LLM itself decides **when to retrieve, what to search for and when to stop**, by reasoning, instead of following fixed rules or few-shot prompts | *Auto-RAG: Autonomous Retrieval-Augmented Generation for Large Language Models* (Yu, Zhang & Feng, 2024), covered in §4. Learn Prompting's [Auto-RAG article](https://learnprompting.org/docs/retrieval_augmented_generation/auto-rag) is a summary of this paper |
| **Industry: another name for agentic RAG** | Agents inside the RAG pipeline make the decisions | The agentic RAG survey (Singh et al.) titles a section *"Safety, Trust, and Governance in Autonomous RAG Systems"* about the same systems it calls agentic RAG. Phidata's *Autonomous RAG* example is one agent that chooses between its knowledge base and web search |
| **The Autonomous RAG lecture** | The **full stack**: every module of the series in one workflow | §2–3 |

**Don't confuse it with AutoRAG** (Kim et al., 2024, [arXiv:2410.20878](https://arxiv.org/abs/2410.20878)). AutoRAG is an AutoML-style tool: it tries many RAG pipeline configurations on your dataset and keeps the best one. It tunes the pipeline **before deployment** and makes no decisions while answering a question.

---

## 2. Core components

| Component | Role | How it's built in LangGraph | Built in |
|---|---|---|---|
| 🧭 **Planner** | Breaks a complex question into sub-questions. Leaves a simple question as it is | A node whose LLM call returns a list of sub-questions (structured output) | [Query Planning](Query%20Planning%20And%20Decomposition.md) §9.1 |
| 🛠️ **Tool selector** | Chooses the source for each (sub-)question: Wikipedia, arXiv, vector DBs, web, APIs | Usually **not a separate component**: the LLM picks tools through **tool calling** (`create_agent` binds the tools to it). A router node with structured output also works | [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md) §11 |
| 📚 **Retriever** | Runs the chosen tool calls and returns the documents | A `ToolNode`, plus one tool per source (retriever tools, Wikipedia, arXiv, web search) | [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md) §7–10 |
| ✍️ **Synthesizer** | Merges the context from all sources into one answer, cites each claim and handles disagreements | A node that labels every passage with its source, then makes one LLM call | [Answer Synthesis](Answer%20synthesis%20From%20Multiple%20sources.md) §11.3–11.4 |
| 🔍 **Reflector** | Checks two things: is the **context** enough and relevant, and is the **answer** complete and supported by that context? | A node whose LLM call returns a verdict (`bool`), an explanation and a better search query | [Self-Reflection](Self%20Reflection%20%26%20Iterative%20Retrival.md) §8.3 |
| 🔁 **Retry loop** | When the reflector says NO: refine the query, try another source, or rewrite the answer | A conditional edge back to retrieval, with an **attempt counter** so the loop always ends | [Self-Reflection](Self%20Reflection%20%26%20Iterative%20Retrival.md) §9, §12 |
| 🧠 **Memory** (optional) | Remembers the conversation. Across conversations it can store failed queries, good past runs or improved instructions | A **checkpointer** for the current conversation, a **store** for long-term memory | [Agent memory](../Agents/Agent%20memory.md) §7 |

**What "learning" means for memory.** The model's weights don't change. "Learning" means the system **saves something and uses it next time**. LangGraph's memory docs name three kinds of long-term memory:

| Type | What it stores | Example in autonomous RAG |
|---|---|---|
| **Semantic** | Facts | What the user's team works on, so the planner knows which knowledge base to try first |
| **Episodic** | Past runs | Questions that were answered well, reused as few-shot examples for the planner |
| **Procedural** | Rules and instructions | The system prompt, rewritten by the LLM from logged failures and user feedback |

---

## 3. The complete flow

The order of the stages:

1. **Query planning and decomposition**: split the question into sub-questions.
2. **ReAct agent**: for each sub-question, the agent reasons about what it needs, calls a tool, observes the result, and repeats. **Chain of Thought is not a separate stage.** It is the reasoning the LLM does *inside* the stages: the planner's reasoning, the *Thought* step of ReAct and the reflector's explanation.
3. **Iterative retrieval check (multiple sources)**: is the context gathered so far enough? If not, refine the query and retrieve again, from the same source or a different one.
4. **Answer synthesis**: merge the context from all sources into one answer, with citations.
5. **Self-reflection**: the LLM judges its own answer against the question and the context. **Good → END. Not good → back to retrieval**, with the reflector's feedback, up to a fixed number of attempts.

```mermaid
flowchart TD
    Q([Query]) --> P["① Query planning & decomposition<br/>→ sub-questions"]
    P --> A["② ReAct agent, per sub-question<br/>Thought (CoT) → Act → Observe"]
    A <--> T[("Tools<br/>vector DB · Wikipedia · arXiv · web")]
    A --> C{"③ Iterative retrieval check<br/>is the context enough?"}
    C -- "no: refine query /<br/>try another source" --> A
    C -- yes --> S["④ Answer synthesis<br/>merge · cite · resolve conflicts"]
    S --> R{"⑤ Self-reflection<br/>complete? grounded?"}
    R -- "good" --> E([END])
    R -- "not good, attempts left:<br/>feedback + better query" --> A
    R -- "not good, out of attempts" --> E
```

Steps ①–② on their own are **agentic RAG**. Adding ③–⑤ (checking, merging and retrying) is what the Autonomous RAG lecture calls **autonomous RAG**.

### A walk-through

Question (from the Answer Synthesis lecture): *"What are transformer agents and how are they evolving in recent research?"* What each stage would do:

| Stage | What happens |
|---|---|
| ① Planner | Two sub-questions: *"What are transformer-based agents?"* and *"What recent research is there on LLM agents?"* |
| ② ReAct agent | *Thought:* a definition is background knowledge, so search Wikipedia. Recent research means arXiv. *Act:* calls `wikipedia_search` and `arxiv_search`. *Observe:* reads the results |
| ③ Retrieval check | The arXiv results are old papers, so recent research isn't covered. The agent refines the query and searches arXiv again |
| ④ Synthesis | One answer: the definition (cited to Wikipedia), recent directions (cited to arXiv), and any point where the sources disagree |
| ⑤ Reflection | Checks every part of the question is answered and every claim is backed by the context. If "how they are evolving" is thin, it says NO, writes a better search query, and the loop goes back to ② |

---

## 4. Auto-RAG: the research version

**Paper:** *Auto-RAG: Autonomous Retrieval-Augmented Generation for Large Language Models*, Tian Yu, Shaolei Zhang and Yang Feng (Institute of Computing Technology, Chinese Academy of Sciences), Nov 2024, [arXiv:2411.19443](https://arxiv.org/abs/2411.19443). Code: [ictnlp/Auto-RAG](https://github.com/ictnlp/Auto-RAG). The paper calls Auto-RAG *"an autonomous iterative retrieval model centered on the LLM's powerful decision-making capabilities"*.

**The problem it targets.** Iterative retrieval (search, read, search again) helps on hard questions, but, in the paper's words, *"existing work often relies on few-shot prompting and manually crafted rules to implement iterative retrieval"*:

- **Iter-RetGen** runs a **fixed** number of iterations.
- **FLARE** retrieves when the model's **token probabilities** drop, which is a hand-made rule.
- **Prompted loops** need few-shot examples in every call, which adds cost at inference.

**The idea.** Treat iterative retrieval as a **multi-turn conversation between the LLM and the retriever**. In each turn the LLM reasons about what it knows so far, then writes either **the next search query** or **the final answer**. The reasoning has three parts:

| Reasoning | What the model does |
|---|---|
| **Retrieval planning** | Works out what knowledge the question needs and what is still missing |
| **Information extraction** | Pulls the useful facts out of the retrieved documents and ignores irrelevant ones |
| **Answer inference** | Combines the facts into the answer once it has enough |

```mermaid
flowchart LR
    Q([question]) --> M["LLM reasons<br/>plan · extract · infer"]
    M -- "next query" --> R[("retriever")]
    R -- documents --> M
    M -- "final answer" --> E([answer])
```

**Example** (from Learn Prompting's article): *"Who was the coach of the team that won the 2010 World Cup?"*

1. The model reasons that it first needs the winner, and searches for it. From the documents it extracts **Spain**.
2. It reasons that it now needs Spain's coach at that tournament, and searches again. It extracts **Vicente del Bosque**.
3. It has everything it needs, so it writes the final answer instead of another query.

**When it stops.** The loop runs while the model's output contains a query and ends when the output contains an answer. If the retrieved documents are irrelevant, the model doesn't answer; it keeps searching. There is a cap: after a set number of retrieval rounds (5 in most experiments, 10 on 2WikiMultihopQA), the model writes its **own** background document from what it already knows, for up to 5 more rounds, then answers without retrieval. Its own knowledge comes *after* retrieval, not before, because the paper found that LLM-generated knowledge can be plausible but made up.

**It's trained, not prompted.**

- About **10,000 example conversations** were synthesized from Natural Questions and 2WikiMultihopQA. Llama-3-8B-Instruct wrote the reasoning, Qwen1.5-32B-Chat rewrote the queries, and only conversations that reached the correct answer were kept.
- **Llama-3-8B-Instruct was fine-tuned** on them for 5 epochs. About 500 examples were already enough for the model to learn the behavior, and more data kept improving it.
- Retrieval used E5-base-v2 over the December 2018 Wikipedia dump.

**Results.** Average over six QA benchmarks (NQ, 2WikiMultihopQA, TriviaQA, PopQA, HotpotQA, WebQuestions). As in the paper, the average mixes exact-match and F1 scores:

| Method | Average |
|---|---|
| **Auto-RAG** | **44.3** |
| *Ablation: same model, few-shot prompted, no fine-tuning* | *38.5* |
| IRCoT | 38.4 |
| Iter-RetGen | 35.5 |
| *Ablation: Auto-RAG trained without the reasoning* | *35.3* |
| Standard RAG | 33.8 |
| Self-RAG | 30.7 |
| FLARE | 30.2 |
| No retrieval | 30.2 |

Two more findings: Auto-RAG **adjusts how many rounds it uses**, so single-hop questions (NQ, TriviaQA) often end after one round while multi-hop questions take more. And because its reasoning is plain text, you can **read why it searched again**.

### Auto-RAG vs the Autonomous RAG lecture's version

| | Auto-RAG (paper) | Autonomous RAG (Autonomous RAG lecture) |
|---|---|---|
| What the LLM decides | When to retrieve, what to search for, when to stop | The same, plus the plan, which source to use, and whether the final answer passes review |
| How it's built | **One fine-tuned model** in a loop with one retriever | **Several prompted LLM calls** wired into a LangGraph graph |
| Planning and checking | Inside the model's reasoning, every turn | Separate planner and reflector nodes |
| Sources | One (Wikipedia) | Several (vector DB, Wikipedia, arXiv, web) |
| Synthesis | Happens in the model's last turn | A dedicated synthesis stage that cites each source |
| Needs training | Yes | No: works with any chat model |

Auto-RAG is stages ②–③ of §3 (search, check, search again) **learned by one model**. It's the same split as between Self-RAG, a trained model, and our [prompted self-reflection](Self%20Reflection%20%26%20Iterative%20Retrival.md), which does the job with extra LLM calls.

**Later work** trains the same behavior with **reinforcement learning** instead of example conversations. The model is rewarded only for getting the final answer right and learns by itself when and what to search. Examples: Search-R1 (Jin et al., 2025, [arXiv:2503.09516](https://arxiv.org/abs/2503.09516)) and R1-Searcher (Song et al., 2025, [arXiv:2503.05592](https://arxiv.org/abs/2503.05592)).

---

## 5. How autonomous is the lecture's flow? Workflow vs agent

Anthropic's *Building Effective Agents* draws a useful line:

- **Workflows**: LLMs and tools follow **predefined code paths**.
- **Agents**: the LLM **directs its own process and tool use**.

The flow in §3 is a **fixed graph**. The developer wires the stages and the loops, and the LLM makes the decisions *inside* them: which sub-questions, which tools, whether the result is good enough. Only stage ② is a true agent. In Anthropic's terms, the whole thing is a workflow built from two known patterns, with an agent inside:

| Pattern (Anthropic) | Where it appears in autonomous RAG |
|---|---|
| **Orchestrator-workers**: a central LLM breaks a task down, hands the parts to workers and combines their results | Planner → one worker per sub-question → synthesis |
| **Evaluator-optimizer**: one LLM call generates, another evaluates and gives feedback, in a loop | Synthesis ⇄ self-reflection |

LangChain describes the same idea as a **scale**: *"how agentic the system is depends on how much control flow the model owns"*. The levels go from a single LLM call, to a chain, to a router, to a **state machine** (a router with loops), and finally to a fully autonomous agent. Autonomous RAG as drawn in §3 is a **state machine**.

That is a strength, not a weakness. A fixed graph with LLM decisions inside it is **predictable, testable, and has a cost ceiling**, because every loop has a cap. Anthropic's advice: start with the simplest system that works, and add stages only when they measurably improve results. Autonomous agents also need stopping conditions, such as a maximum number of iterations.

---

## 6. Building it (the Autonomous RAG lecture's assignment)

The assignment: build one LangGraph workflow with all the stages from §3. Every piece already exists in the series:

| Stage | LangGraph piece | Where the code is |
|---|---|---|
| ① Planning | `planner` node → `sub_questions: list[str]` | [Query Planning](Query%20Planning%20And%20Decomposition.md) §9.1 |
| Fan out per sub-question | `Send`, one branch per sub-question, run in parallel | [Query Planning](Query%20Planning%20And%20Decomposition.md) §11 |
| ② ReAct agent | `create_agent(model, tools)` used as a node | [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md) §11–12 |
| Sources | Retriever tools, Wikipedia, arXiv, web search | [ReAct](../Agentic%20Rag/ReAct%20Agent%20Architecture%20Implementation%20With%20LangGraph.md) §7–10, [Answer Synthesis](Answer%20synthesis%20From%20Multiple%20sources.md) §9 |
| ③ Retrieval check | Reflector-style node + conditional edge back to retrieval | [Self-Reflection](Self%20Reflection%20%26%20Iterative%20Retrival.md) §12 |
| ④ Synthesis | Label passages by source, then one `synthesize` call | [Answer Synthesis](Answer%20synthesis%20From%20Multiple%20sources.md) §11.3–11.4 |
| ⑤ Self-reflection + retry | `reflector` node, `route_after_reflection`, `MAX_ATTEMPTS` | [Self-Reflection](Self%20Reflection%20%26%20Iterative%20Retrival.md) §8.3, §9 |
| Memory (optional) | `checkpointer=` and `store=` at `compile()` | [Agent memory](../Agents/Agent%20memory.md) §7 |

Design rules the earlier notes already proved:

- **Cap every loop.** Both the retrieval check and the reflection loop need an attempt counter. Without one, a critic that always says NO runs forever.
- **Make NO actionable.** The reflector writes *what is missing* and a *better search query*, and the next retrieval uses them. A bare NO only repeats the same search.
- **Give the critic the context.** It can only check that an answer is *grounded* if it sees what the answer was written from.
- **Label every passage with its source** before synthesis, so the answer can cite and the reflector can check.
- **Keyword sources need keyword queries.** Wikipedia and arXiv search by keywords, so send them short queries, not the full question.
- **Use structured output for decisions** (sub-questions, YES/NO verdicts), not free text you have to parse.

---

## 7. Agentic RAG vs autonomous RAG

**There is no agreed line between the two.** The agentic RAG survey (Singh et al., 2025) already lists **reflection, planning, tool use and multi-agent collaboration** as agentic patterns, and it calls the same systems "autonomous RAG systems" in one of its section titles. LangGraph's own *Agentic RAG* tutorial grades the retrieved documents and rewrites the question when they're irrelevant. Andrew Ng chose the adjective *agentic* on purpose, because systems are agentic **to different degrees**, not either agents or not. The Auto-RAG paper (§4) uses "autonomous" for one narrower thing: the model decides its own retrieval.

So the useful comparison is a **basic agentic RAG** (one ReAct agent with retriever tools) against the **full stack** the Autonomous RAG lecture calls autonomous RAG. They sit at two points on the same scale:

| Concept | Agentic RAG (basic) | Autonomous RAG (full stack) |
|---|---|---|
| 🧩 **Definition** | An LLM agent **reasons and acts with tools**: it decides whether to retrieve, and from where | Agentic RAG with every module wired in: it **plans, retrieves from several sources, reflects, retries** and optionally remembers |
| 🎯 **Focus** | Reasoning and tool use (ReAct) | Finishing the task end to end, with quality checks and recovery |
| ⚙️ **Behavior** | Think → Act → Observe → … → Answer | Plan → (Think → Act → Observe)… → Synthesize → Reflect → Retry → (Learn) → Answer |
| 🧭 **Planner** | **Implicit**: the agent chooses its next step one at a time, with no up-front plan | **Explicit**: a planner splits the question into sub-questions before retrieval |
| 🔁 **Retry logic** | The agent may call another tool if a result looks weak, but nothing checks the final answer | A built-in loop: reflection says NO → refine the query, switch source or rewrite, up to a cap |
| 🔍 **Self-reflection** | An optional add-on | A core stage: it checks the retrieved context and the answer before finishing |
| 🛠️ **Tool use** | The LLM picks tools through tool calling | The same mechanism, plus tools chosen per sub-question and a switch of source after a failed check |
| 💡 **Learning loop** | Usually none | Optional: memory of failed queries, good examples or improved prompts. No weight updates |
| 💰 **Cost and latency** | A few LLM calls | Many more: planner, an agent loop per sub-question, synthesis and reflection, times the number of attempts |

**For interviews:** autonomous RAG is agentic RAG at the high end of the autonomy scale. The system owns more of the control flow (planning, checking, retrying), which buys reliability on complex questions at the price of more LLM calls, latency and debugging effort. If the interviewer means the Auto-RAG paper, autonomy means the model itself decides when to retrieve, what to search for and when to stop.

---

## 8. Sources

| Source | What it says |
|---|---|
| **Yu, Zhang & Feng, 2024**, *Auto-RAG: Autonomous Retrieval-Augmented Generation for Large Language Models* ([arXiv:2411.19443](https://arxiv.org/abs/2411.19443)) | The research meaning of autonomous RAG: a fine-tuned LLM decides when to retrieve, what to search for and when to stop (§4) |
| **Learn Prompting**, [*Auto-RAG*](https://learnprompting.org/docs/retrieval_augmented_generation/auto-rag) (Kuka, 2025) | A plain-language summary of the Auto-RAG paper, with the 2010 World Cup example |
| **Singh et al., 2025**, *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG* ([arXiv:2501.09136](https://arxiv.org/abs/2501.09136)) | Agentic RAG puts autonomous agents into the RAG pipeline, using four patterns: reflection, planning, tool use and multi-agent collaboration. It uses "autonomous RAG systems" for the same systems, without a separate definition |
| **Andrew Ng**, *The Batch* issue 253 (June 2024) | Use the adjective *agentic*, because systems are agentic **to different degrees**. Arguing over what is a "true agent" isn't useful |
| **LangChain**, [*What is an agent?*](https://www.langchain.com/blog/what-is-an-agent) | An agent is a system where an LLM decides the control flow. How agentic it is depends on how much of the control flow the model owns |
| **Anthropic**, [*Building Effective Agents*](https://www.anthropic.com/engineering/building-effective-agents) (Dec 2024) | Workflows (predefined code paths) vs agents (the LLM directs itself). Start simple, add complexity only when it helps, and give agents stopping conditions |
| **Kim et al., 2024**, *AutoRAG* ([arXiv:2410.20878](https://arxiv.org/abs/2410.20878)) | A different idea with a similar name: automatic search for the best RAG pipeline configuration on a dataset |

Named architectures from the survey that are close to the flow in §3:

| Architecture | Idea | Matching stage in §3 |
|---|---|---|
| **Corrective RAG** (CRAG, Yan et al., 2024) | A grader rates the retrieved documents. Bad results trigger a web search as a fallback | ③ Retrieval check |
| **Adaptive RAG** (Jeong et al., 2024) | A classifier chooses no retrieval, single-step or multi-step retrieval based on how complex the question is | ① Planning: decide how much work a question needs |
| **Self-RAG** (Asai et al., 2023) | A fine-tuned model writes reflection tokens: should I retrieve, is this passage relevant, is this sentence supported? | ⑤ Self-reflection (our version is prompted, not trained) |

---

## Practical tips

- **Don't build the full stack by default.** The agentic RAG survey's own lesson: *"Agentic RAG should not be viewed as a universal replacement for traditional RAG."* Start with plain RAG or one ReAct agent, measure on a test set ([RAG Evaluation Framework](../RAG%20Evaluation%20Framework.md)), and add a stage only when it fixes failures you can see.
- **Fix retrieval first.** Also from the survey: *"Agentic reasoning cannot compensate for consistently poor retrieval."* Better chunking, hybrid search or reranking ([Retrieval](../Retrieval/)) often helps more than another loop.
- **Skip planning for simple questions.** Let the planner return the question unchanged, as in our planner prompt. Decomposing a one-hop question only adds calls.
- **Set a budget.** The survey warns that *"unrestricted autonomy risks excessive tool invocation, redundant reasoning loops, or misaligned objectives."* Cap sub-questions, agent tool calls (`recursion_limit`) and reflection attempts. Worst-case cost is roughly (sub-questions × agent steps) + synthesis + reflection, times the number of attempts.
- **Trace every run** in [LangSmith](../Langsmith.md). With this many LLM decisions, you need to see which stage went wrong.
- **Keep private data private.** When internal documents and web search are in the same agent, tell it never to put internal content into web queries (as in our ReAct system prompt).
- **Long-term memory is opt-in.** Add a store only when there's something concrete to remember, such as failed queries or user preferences, and review what gets written to it.

---

## Summary

- **Autonomous RAG** = a RAG system that **plans, acts, reflects and improves** on its own. In the Autonomous RAG lecture, it is the series' techniques (ReAct, CoT, query planning, multi-source retrieval, self-reflection) **combined into one workflow**.
- **Components:** planner, tool selector (in practice, the LLM's tool calling), retriever, synthesizer, reflector, retry loop, and optional memory.
- **Flow:** plan → ReAct agent per sub-question (CoT inside) → iterative retrieval check across sources → synthesis → self-reflection → END, or back to retrieval up to a cap.
- **Auto-RAG** (Yu, Zhang & Feng, 2024) is the research version: one fine-tuned LLM decides when to retrieve, what to search for and when to stop, in a multi-turn loop with the retriever.
- **The lecture's flow is mostly a workflow, not a free agent.** The graph is fixed, and the LLM decides inside it. That keeps it predictable and bounded.
- **Agentic vs autonomous is a scale, not two categories.** The lecture's autonomous RAG is the high end of agentic RAG, where the system also owns planning, checking and retrying.

---

## Key takeaways

1. "Autonomous RAG" has **three meanings**: the Auto-RAG paper (the model decides its own retrieval), a synonym for agentic RAG, and the Autonomous RAG lecture's full stack. Don't confuse any of them with **AutoRAG**, a pipeline-tuning tool.
2. The lecture's autonomous RAG is the earlier modules **wired together**. Each module is reusable on its own.
3. **CoT runs inside the stages** (planner, ReAct *Thought*, reflector). It isn't a separate box in the flow.
4. **Self-reflection plus a capped retry loop** is what turns agentic RAG into the full-stack version.
5. Auto-RAG gets the search-check-search loop from **fine-tuning one model**. The lecture's version gets it from **prompted LLM calls in a graph**, with no training.
6. "Learning" means **memory** (store, few-shot examples, refined prompts), never weight updates.
7. More autonomy means **more LLM calls, more latency and harder debugging**. Add stages only when they measurably help.

# Debugging with Azure

> Companion to [Debugging with LangSmith Studio](Debugging%20with%20LangSmith%20Studio.md). This note covers the Microsoft and Azure way of debugging a RAG stack built from **LangChain ingestion → Azure AI Search → a LangGraph (ReAct) agent**. All traces and data stay in **your own Azure subscription**.

**Goal:** when the agent gives a bad answer, find **where** it went wrong:
- Was the right chunk never indexed?
- Was it in the index but not retrieved?
- Did the LLM call the wrong tool or pass the wrong arguments?
- Did it get the right context and still answer badly?

This note covers:
- **The map (§1–3):** where RAG breaks, which Microsoft tool answers which question, and setup.
- **Tracing (§4):** `AzureAIOpenTelemetryTracer` follows one request from the user's question through retrieval and tool calls to the answer, and shows it in Application Insights.
- **Retrieval (§5):** seeing **why** Azure AI Search ranked the results the way it did.
- **Ingestion (§6):** checking what actually got into the index.
- **Evaluation (§7):** Foundry evaluators for tool calling and groundedness across many questions.
- **Local debugging (§8)**, **storing traces in Cosmos DB (§9)**, and **privacy and cost (§10).**

---

## 1. Where a RAG agent goes wrong

```mermaid
flowchart LR
    subgraph Ingest["Offline: ingestion"]
        D[Documents] --> C[LangChain<br/>load · split · embed] --> I[(Azure AI Search<br/>index)]
    end
    subgraph Online["Online: one user request"]
        U[User question] --> A[LangGraph agent<br/>LLM]
        A -- "tool call" --> T[search_docs tool]
        T --> R[Retriever] --> I
        R -- "chunks" --> T --> A
        A --> F[Final answer]
    end
```

| Stage | What can go wrong | Symptom |
|---|---|---|
| **Ingestion** | Bad chunking, lost metadata, a document never uploaded | The answer is in the source PDF, but no search ever returns it |
| **Retrieval** | Wrong ranking, a too-strict filter, a weak embedding match | The right chunk exists but doesn't make the top-k results |
| **Tool calling** | Wrong tool, a poor search query, a missing filter argument | The agent searches for "password" when the user asked about "MFA reset" |
| **Generation** | Ignores the context, hallucinates, cites the wrong source | The right chunk was retrieved, but the answer contradicts it |
| **Performance** | Slow search, too many loop iterations, token blow-up | Slow or expensive answers |

## 2. The toolbox: which tool answers which question

| Question | Tool | Section |
|---|---|---|
| "What happened in this request: which node, tool, arguments, chunks and tokens?" | **`AzureAIOpenTelemetryTracer`** → Application Insights | §4 |
| "Why did search rank these chunks, and where is the one I expected?" | Azure AI Search **`debug`** option + Search Explorer | §5 |
| "Is the document even in the index, and are its chunks sensible?" | Checks in your ingestion code + Search Explorer | §6 |
| "Is tool calling and groundedness OK across 100 test questions?" | **Foundry evaluators** (`langchain-azure-ai` integration) | §7 |
| "Debug on my machine, with nothing sent to the cloud" | **Foundry Toolkit** for VS Code + the VS Code debugger | §8 |
| "Keep traces where my app can read them" | A custom **Cosmos DB** span exporter, next to Application Insights | §9 |

## 3. Setup

```bash
pip install -U "langchain-azure-ai[opentelemetry]" azure-identity azure-search-documents langgraph
az login        # DefaultAzureCredential uses your Azure CLI login locally
```

```bash
# .env
FOUNDRY_PROJECT_ENDPOINT=https://<resource>.services.ai.azure.com/api/projects/<project>
# or point straight at an Application Insights resource:
APPLICATION_INSIGHTS_CONNECTION_STRING=InstrumentationKey=...;IngestionEndpoint=...
AZURE_SEARCH_ENDPOINT=https://<search-service>.search.windows.net
AZURE_SEARCH_INDEX=docs-index
```

Checked with `langchain-azure-ai` 1.4.1, `azure-search-documents` 12.1.0, `langgraph` 1.2.24 and `azure-core` 1.41.

---

## 4. Tracing the whole RAG with `AzureAIOpenTelemetryTracer`

The tracer is a LangChain **callback**. It turns every step of a LangGraph run into an OpenTelemetry **span**: a timed record with attributes. It sends those spans to **Application Insights**.

### 4.1 Create the tracer once

```python
import os
from azure.identity import DefaultAzureCredential
from langchain_azure_ai.callbacks.tracers import AzureAIOpenTelemetryTracer

tracer = AzureAIOpenTelemetryTracer(
    project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],  # finds the project's App Insights
    credential=DefaultAzureCredential(),                      # (or: connection_string=...)
    name="rag-app",
    agent_id="support-rag-bot",          # becomes gen_ai.agent.id on every span
    trace_all_langgraph_nodes=True,      # one span per LangGraph node
    # enable_content_recording=True,     # default: prompts, chunks, tool args are recorded (see §10)
    # trace_state=True,                  # also record the full graph state on each node span
)
```

Creating the tracer also sets up the export to Azure Monitor (`configure_azure_monitor`) for the whole app. It additionally records **metrics** for token usage and operation duration.

### 4.2 Attach it to your graph

```python
from langchain_core.messages import HumanMessage

config = {
    "configurable": {"thread_id": "user-42"},   # becomes gen_ai.conversation.id
    "callbacks": [tracer],
}
result = graph.invoke({"messages": [HumanMessage("How do I reset my password?")]}, config)
```

You can also attach it permanently with `graph = graph.with_config({"callbacks": [tracer]})`.

### 4.3 Wrap each request in a parent span, so that everything lands in one trace

**Gotcha, verified:** spans that **you** create, and the spans the **Azure SDK** creates for its HTTP calls (such as the actual request to Azure AI Search), are **not** linked to the LangGraph spans automatically. On their own they each start a separate trace. The fix is to open one parent span per request. Everything then shares one trace ID, which means one end-to-end view in Application Insights:

```python
from opentelemetry import trace

app_tracer = trace.get_tracer("rag-app")     # create AFTER AzureAIOpenTelemetryTracer (it sets up export)

def answer(question: str, user_id: str) -> str:
    with app_tracer.start_as_current_span("chat_request") as span:
        span.set_attribute("app.user_id", user_id)
        result = graph.invoke({"messages": [HumanMessage(question)]},
                              {"configurable": {"thread_id": user_id}, "callbacks": [tracer]})
        return result["messages"][-1].content
```

If the request arrives over HTTP and an upstream service already started a trace, use `with tracer.use_propagated_context(headers=request.headers):` around `invoke` to join **that** trace instead.

### 4.4 What one request looks like

This is a real span tree from a ReAct RAG agent: a `rewrite_query` node, an `agent` node with the LLM, and `tools` with a `search_docs` tool backed by the retriever from §5. A scripted LLM and a local fake Azure AI Search endpoint stood in for the real services.

```text
▸ chat_request                                ← your parent span (§4.3)
  ▸ invoke_agent rag                          ← the whole graph run: question, final answer, total tokens
    ▸ invoke_agent rewrite_query              ← each node
  ▸ rewrite_query.custom                      ← your own span (joined thanks to the parent span)
    ▸ invoke_agent agent
      ▸ chat                                  ← LLM call #1 → decides: tool_call search_docs({"query": "reset password"})
      ▸ invoke_agent tools_condition          ← the router's decision
    ▸ invoke_agent tools
      ▸ execute_tool search_docs              ← tool name, arguments, result
      ▸ execute_tool AzureSearchDebugRetriever← retrieval: query + chunks + their scores (§5)
  ▸ _SearchClientOperationsMixin.search       ← Azure SDK span for the actual Search call
    ▸ POST                                    ← the HTTP request to Azure AI Search (latency)
    ▸ invoke_agent agent
      ▸ chat                                  ← LLM call #2 → generates the final answer from the chunks
```

A ReAct loop with several searches shows as repeated `agent → tools → agent` blocks, in order.

### 4.5 What each span tells you

| RAG stage | Span | Attributes to look at |
|---|---|---|
| **User input** | `invoke_agent <graph>` | `gen_ai.input.messages`, `gen_ai.conversation.id`, total `gen_ai.usage.*_tokens` |
| **Each node** | `invoke_agent <node>` | `metadata.langgraph_node`, plus `gen_ai.agent.state` (the full state) if `trace_state=True` |
| **LLM decision / generation** | `chat` | `gen_ai.system_instructions`, `gen_ai.input.messages` (everything the LLM saw, including retrieved chunks), `gen_ai.output.messages` (text or `tool_call` with arguments), `gen_ai.usage.input_tokens` / `output_tokens`, `gen_ai.request.model` |
| **Tool calling** | `execute_tool <tool>` | `gen_ai.tool.name`, `gen_ai.tool.call.arguments`, `gen_ai.tool.call.result` |
| **Retrieval** | `execute_tool <Retriever>` (`gen_ai.tool.type = retriever`) | `gen_ai.retriever.query`, `gen_ai.retriever.results` (content **and metadata**, including scores if you keep them, see §5) |
| **Search latency** | `POST` (Azure SDK) | Duration of the HTTP call to Azure AI Search |

Every span also has a **duration**, so slow steps stand out.

**Retrieval only shows up if it goes through LangChain:** a retriever, a vector store's `.as_retriever()`, or a `@tool`. If a node calls the Search SDK directly, you get only the node span and the SDK's HTTP span, with **no query and no results**. Use a retriever (§5.2) or record them yourself on a custom span.

### 4.6 Useful options

| Option | Effect |
|---|---|
| `trace_all_langgraph_nodes=True` | A span for every node. Without it, some nodes are skipped |
| Node metadata `{"otel_trace": False}` | Skip a noisy node |
| Node metadata `{"agent_name": "Retriever", "agent_description": "..."}` | A nicer span name and description |
| Any metadata key starting with `gen_ai.` | Forwarded as a span attribute |
| `trace_state=True` (with `max_state_size`, default 32,768 characters) | Records the full graph state on node spans, so your own fields (such as `rewritten_query`) become visible |
| `message_keys` / `message_paths` | Tells the tracer where the messages are if your state doesn't use `messages` |
| `enable_content_recording=False` | Hides message contents and tool arguments (§10) |

```python
builder.add_node("retrieve", retrieve, metadata={"agent_name": "Retriever"})
builder.add_node("log_metrics", log_metrics, metadata={"otel_trace": False})
```

### 4.7 Where to look in Azure

1. **Azure portal → your Application Insights → Investigate → Agents (Preview).** This dashboard shows agent, model and tool activity. Click **View Traces with Agent Runs**, then pick a trace to see its tree and attributes.
2. **Transaction search / end-to-end transaction view:** open any span to see the whole trace on one timeline, including the Azure Search HTTP call, thanks to §4.3.
3. **Foundry portal:** register the agent under **Build → Agents → New agent → Link external agent**, with the same **OTel agent ID** as your `agent_id`. Then use **Manage → Fleet → Agents → Traces**.
4. **KQL in Logs:** these spans are stored in the `dependencies` table, and their attributes in `customDimensions`. The column names below follow the standard Azure Monitor mapping. I couldn't run these queries against a live workspace.

```kusto
// Every tool call in the last hour: which tool, which arguments, what came back
dependencies
| where timestamp > ago(1h)
| where tostring(customDimensions["gen_ai.operation.name"]) == "execute_tool"
| project timestamp, operation_Id, name, duration,
          args   = tostring(customDimensions["gen_ai.tool.call.arguments"]),
          result = tostring(customDimensions["gen_ai.tool.call.result"])
```

```kusto
// What the retriever returned for each query
dependencies
| where tostring(customDimensions["gen_ai.tool.type"]) == "retriever"
| project timestamp, operation_Id,
          query   = tostring(customDimensions["gen_ai.retriever.query"]),
          results = tostring(customDimensions["gen_ai.retriever.results"])
```

```kusto
// Token usage per conversation
dependencies
| where tostring(customDimensions["gen_ai.operation.name"]) == "chat"
| summarize input_tokens  = sum(toint(customDimensions["gen_ai.usage.input_tokens"])),
            output_tokens = sum(toint(customDimensions["gen_ai.usage.output_tokens"])),
            llm_calls     = count()
          by conversation = tostring(customDimensions["gen_ai.conversation.id"])
| order by input_tokens desc
```

`operation_Id` is the trace ID: paste it into Transaction search to open the full tree.

### 4.8 How to read a bad answer (the debugging walk)

Open the trace of the bad answer and go **top to bottom**:

| Step | Look at | If it's wrong → it's a… |
|---|---|---|
| 1 | The first `chat` span's output: did the LLM call `search_docs`, with a sensible query? | **Tool-calling / prompt** problem |
| 2 | The retriever span: is the right chunk in `gen_ai.retriever.results`? | **Retrieval** problem → §5 |
| 3 | If it's missing from results, does the chunk exist in the index? | **Ingestion** problem → §6 |
| 4 | The last `chat` span's input: did the right chunk actually reach the LLM? | **Context-building** problem (truncation, formatting) |
| 5 | The last `chat` span's output: does it match the chunk? | **Generation** problem: prompt, model or temperature |
| 6 | Durations and token counts | **Performance**: too many loops, chunks too big |

**Example:** the user asks "How do I reset MFA?" and the bot explains password reset. The trace shows `search_docs({"query": "reset password"})`, so the LLM rewrote the question badly. That's step 1, a tool-calling problem. You fix the tool description or the system prompt, not the index.

---

## 5. Debugging retrieval in Azure AI Search

### 5.1 The problem: LangChain's retriever drops the scores

`AzureSearch(...).as_retriever()` from `langchain_azure_ai.vectorstores` returns only the documents. The search **scores are thrown away**, so the trace shows *which* chunks came back but not *why*. Azure AI Search can explain its ranking with the **`debug`** option (`"vector"`, `"semantic"`, `"queryRewrites"`, `"innerHits"`, `"all"`). It returns, for each document:
- the **keyword (BM25) score** and **each vector similarity**, before they are fused into the hybrid score (RRF);
- what the **semantic reranker** did.

### 5.2 A retriever that keeps scores and debug info

This retriever runs a hybrid search (keyword + vector, plus semantic reranking if configured) and puts every score into the document metadata. Because it's a LangChain retriever, the tracer records it all automatically in `gen_ai.retriever.results`.

```python
import json
from typing import Any, List
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever

class AzureSearchDebugRetriever(BaseRetriever):
    """Hybrid search on Azure AI Search that keeps scores and debug info in the metadata."""
    client: Any                     # azure.search.documents.SearchClient
    embeddings: Embeddings          # the SAME embedding model used at ingestion
    k: int = 5
    content_field: str = "content"          # LangChain AzureSearch default field names
    vector_field: str = "content_vector"
    semantic_configuration: str | None = None
    debug: str | None = "vector"            # "vector", "semantic", "all", or None in production

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        results = self.client.search(
            search_text=query,                                    # keyword (BM25) part
            vector_queries=[VectorizedQuery(vector=self.embeddings.embed_query(query),
                                            k_nearest_neighbors=50, fields=self.vector_field)],
            query_type="semantic" if self.semantic_configuration else None,
            semantic_configuration_name=self.semantic_configuration,
            top=self.k,
            debug=self.debug,
        )
        docs = []
        for r in results:
            meta = json.loads(r.get("metadata") or "{}")            # LangChain stores metadata as a JSON string
            meta["id"] = r.get("id")
            meta["search_score"] = r.get("@search.score")            # final hybrid (RRF) score
            meta["reranker_score"] = r.get("@search.reranker_score") # semantic reranker, 0-4
            info = r.get("@search.document_debug_info")
            sub = info.vectors.subscores if info and info.vectors else None
            if sub:
                meta["keyword_score"] = sub.text.search_score if sub.text else None   # BM25
                meta["vector_scores"] = {f: s.vector_similarity                     # per vector field
                                         for v in (sub.vectors or []) for f, s in v.items()}
            docs.append(Document(page_content=r[self.content_field], metadata=meta))
        return docs
```

Use it as the agent's search tool:

```python
import os
from azure.identity import DefaultAzureCredential
from langchain_core.tools import tool
from langchain_azure_ai.embeddings import AzureAIOpenAIApiEmbeddingsModel

retriever = AzureSearchDebugRetriever(
    client=SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], os.environ["AZURE_SEARCH_INDEX"],
                        DefaultAzureCredential()),
    embeddings=AzureAIOpenAIApiEmbeddingsModel(project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
                                               credential=DefaultAzureCredential(),
                                               model="text-embedding-3-large"),  # same as ingestion
    k=5,
    semantic_configuration="default",
    debug="all",
)

@tool
def search_docs(query: str) -> str:
    """Search the company knowledge base. Use short, specific queries."""
    docs = retriever.invoke(query)
    return "\n\n".join(f"[{d.metadata.get('source')}, p.{d.metadata.get('page')}]\n{d.page_content}"
                       for d in docs)
```

What the trace then shows for the retriever span:

```json
[{"metadata": {"source": "Doc A", "page": 3, "id": "doc-a-3",
               "search_score": 0.0331, "reranker_score": 2.87,
               "keyword_score": 4.12, "vector_scores": {"content_vector": 0.766}},
  "content": "Go to Settings > Security to reset your password."}]
```

The request the SDK sends includes `"debug": "all"`, `"queryType": "semantic"`, `"semanticConfiguration": "default"` and `"top": 5`, plus the vector query. The `debug` option is part of the GA REST API (2026-04-01) and of `azure-search-documents` 12.x.

### 5.3 How to read the scores

| Score | Range | What it tells you |
|---|---|---|
| `search_score` (hybrid) | Small, about 0.01–0.05 (RRF) | The final rank. Compare it with other results, not with a fixed threshold |
| `keyword_score` (BM25) | 0 and up, unbounded | Did the chunk share **words** with the query? |
| `vector_scores` (similarity) | Cosine similarity, in practice about 0–1 (higher = closer) | Did the chunk share **meaning** with the query? |
| `reranker_score` | 0–4 | Does the chunk actually **answer** the query? Above about 2 is usually useful |

| What you see | Likely cause | Fix |
|---|---|---|
| Right chunk: high keyword score, low vector score | Embedding mismatch: a different model at query time, or the chunk is mostly noise | Use the same embedding model, clean the chunks |
| Right chunk: high vector score, keyword score 0 | The user's words differ from the document's (synonyms, acronyms) | Fine for hybrid. Consider query rewriting or synonym maps |
| Right chunk missing entirely | Filter too strict, `k` too small, or not indexed | Check the filter, raise `k_nearest_neighbors`, then §6 |
| Many results with reranker score below 1 | Chunks are related but don't answer the question | Better chunking (keep sections together), better queries |
| Good chunk ranked 4th, but `k=3` | Ranking is close | Raise `k`, or rely on the semantic reranker |

Turn `debug` **off** (`None`) in production: it adds work to every query. Use it while investigating.

### 5.4 Try queries by hand: Search Explorer

In the **Azure portal → your search service → Indexes → (index) → Search explorer**, switch to **JSON view** and run:

```json
{
  "search": "reset MFA",
  "vectorQueries": [{ "kind": "text", "text": "reset MFA", "fields": "content_vector", "k": 50 }],
  "queryType": "semantic",
  "semanticConfiguration": "default",
  "debug": "all",
  "select": "id, content, metadata",
  "top": 5
}
```

`"kind": "text"` needs a **vectorizer** defined on the index. LangChain ingestion usually doesn't create one. Without it, test the keyword part here and the vector part from code (§5.2).

### 5.5 Logs and Debug Sessions

- **Diagnostic settings → Log Analytics** on the search service records every query with its latency and status. Use it to find slow or throttled queries.
- **Debug Sessions** (in the portal) debug **indexer skillsets** only. If you ingest with LangChain, which pushes documents directly, they don't apply. Use §6 instead.

---

## 6. Debugging ingestion (LangChain → Azure AI Search)

Loaders and text splitters don't produce spans, so ingestion needs explicit checks.

**Before upload:** check your chunks.

```python
import statistics

sizes = [len(c.page_content) for c in chunks]
print(f"{len(chunks)} chunks | min {min(sizes)} | median {statistics.median(sizes)} | max {max(sizes)} chars")

no_source = [c for c in chunks if not c.metadata.get("source")]
tiny      = [c for c in chunks if len(c.page_content) < 100]     # often headers/footers/noise
print(f"{len(no_source)} without source, {len(tiny)} tiny chunks")
print(tiny[:3])                                                   # look at them!
```

**After upload:** check the index.

```python
from azure.search.documents import SearchClient

client = SearchClient(os.environ["AZURE_SEARCH_ENDPOINT"], os.environ["AZURE_SEARCH_INDEX"],
                      DefaultAzureCredential())
print("documents in index:", client.get_document_count())        # should match len(chunks)

# Is a sentence I KNOW is in the source findable at all?
for r in client.search(search_text='"reset your MFA device"', top=3, select=["id", "content", "metadata"]):
    print(r["id"], r["metadata"], r["content"][:120])
```

| Check | Catches |
|---|---|
| Document count ≠ chunk count | Failed uploads (check the results of `add_documents`) |
| A known exact phrase returns nothing | The document was never ingested, or the text was garbled (scanned PDF, tables) |
| Many tiny chunks | Headers, footers or page numbers indexed as content: noise that wins keyword matches |
| `metadata` missing `source` / `page` | No citations, and nothing to filter on |

> **Gotcha:** LangChain's `AzureSearch` stores all metadata as **one JSON string** in a `metadata` field, so you **can't filter** on `source` or `date` in the search query. To filter, define your own filterable fields when creating the vector store (the `fields=[...]` argument).

---

## 7. Evaluating at scale: tool calling and groundedness with Foundry evaluators

Tracing explains **one** request. To know whether tool calling is right **in general**, run test questions through the agent and let LLM-judge evaluators score them. `langchain-azure-ai` connects LangGraph to the **Foundry** evaluators.

### 7.1 Convert a LangGraph run into evaluator input

```python
from langchain_azure_ai.evaluation.converter import messages_to_foundry_format, tool_schemas_to_foundry_format

result = graph.invoke({"messages": [HumanMessage("How do I reset my password?")]}, config)
data = messages_to_foundry_format(
    result["messages"],
    tool_definitions=tool_schemas_to_foundry_format([search_docs]),
)
```

This produces the format the evaluators expect: `query` (system + user messages), `response` (tool calls, tool results, final answer) and `tool_definitions`:

```json
{"query":    [{"role": "system", "content": "Answer from the docs."},
              {"role": "user", "content": [{"type": "text", "text": "How do I reset my password?"}]}],
 "response": [{"role": "assistant", "content": [{"type": "tool_call", "name": "search_docs",
                                                 "arguments": {"query": "reset password"}, "tool_call_id": "call_1"}]},
              {"role": "tool", "tool_call_id": "call_1",
               "content": [{"type": "tool_result", "tool_result": "[Doc A, p.3] Go to Settings > Security."}]},
              {"role": "assistant", "content": [{"type": "text", "text": "Go to Settings > Security [Doc A, p.3]."}]}],
 "tool_definitions": [{"name": "search_docs", "description": "Search the knowledge base.",
                       "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]}
```

If your system prompt is added **inside** the node rather than stored in the state, add it to the list yourself, e.g. `[SystemMessage(SYSTEM_PROMPT)] + result["messages"]`. Task Adherence and Tool Call Accuracy judge against it.

### 7.2 Run the evaluators (preview)

```python
from langchain_azure_ai.evaluation.foundry import FoundryEvaluatorSuite

suite = FoundryEvaluatorSuite.from_config(
    project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
    deployment_name="gpt-4.1",                    # the JUDGE model deployment
    evaluator_configs=[
        {"name": "Tool call accuracy", "evaluator_name": "builtin.tool_call_accuracy"},
        {"name": "Tool input accuracy", "evaluator_name": "builtin.tool_input_accuracy"},
        {"name": "Groundedness",        "evaluator_name": "builtin.groundedness"},
        {"name": "Task adherence",      "evaluator_name": "builtin.task_adherence"},
    ],
)

test_questions = ["How do I reset my password?", "Who approves travel above 5000 EUR?", "Reset MFA on a new phone"]
for q in test_questions:
    result = graph.invoke({"messages": [HumanMessage(q)]}, {"configurable": {"thread_id": f"eval-{q}"}})
    data = messages_to_foundry_format(result["messages"],
                                      tool_definitions=tool_schemas_to_foundry_format([search_docs]))
    for r in suite.evaluate_all(**data, tracer=tracer):       # tracer= links results to the trace
        print(f"{q[:35]:35} | {r.evaluator_name:20} | passed={r.passed} score={r.score} | {r.explanation}")
suite.close()
```

This wrapper runs the evaluations **in your Foundry project**. It is marked **preview** ("may change"). Each result has `passed`, `score`, `label` and `explanation`.

| Evaluator (`builtin.…`) | Checks | Output |
|---|---|---|
| `tool_call_accuracy` | Right tools, right parameters, no redundant calls | 1–5, pass at ≥ 3 |
| `tool_selection` | Chose the necessary tools only | Pass/Fail |
| `tool_input_accuracy` | Every parameter correct (type, format, value) | Pass/Fail |
| `tool_output_utilization` | Used the tool results correctly in the answer | Pass/Fail |
| `tool_call_success` | Tool calls didn't error | Pass/Fail |
| `groundedness` | The answer is supported by the retrieved context | 1–5 |
| `task_adherence` (preview) | Followed the system prompt's rules | Pass/Fail |
| `intent_resolution` (preview) | Understood what the user wanted | 1–5, pass at ≥ 3 |
| `tool_use_quality` (preview, composite) | All five tool checks in **one** judge call (cheaper). Microsoft recommends a GPT-5.6-family judge | Per-component scores |

- **Your `search_docs` is a "function tool"**, which these evaluators support. Microsoft advises **against** the tool evaluators for its **built-in** "Foundry IQ (Azure AI Search)" tool. That restriction doesn't apply to your own tool that calls Azure AI Search.
- For **large test sets**, upload a dataset and run a cloud evaluation (`azure-ai-projects`, `client.evals`), or use the Foundry portal. See also [RAG Evaluation Framework](RAG%20Evaluation%20Framework.md) for retrieval metrics.

---

## 8. Local debugging: nothing leaves your machine

### 8.1 The same tracer, shown in VS Code (Foundry Toolkit)

**Foundry Toolkit** (formerly AI Toolkit) is a VS Code extension with a **local trace viewer**. Open its **Tracing** view and click **Start Collector**. It listens for OpenTelemetry data on `http://localhost:4318`. Then send the tracer's spans there instead of to Azure:

```python
# pip install opentelemetry-exporter-otlp-proto-http
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint="http://localhost:4318/v1/traces")))
trace.set_tracer_provider(provider)

tracer = AzureAIOpenTelemetryTracer(
    auto_configure_azure_monitor=False,   # don't send to Azure; use the provider above
    agent_id="support-rag-bot",
    trace_all_langgraph_nodes=True,
)
```

The graph code is the same as in §4. Only the destination changes. The same setup works with any local OpenTelemetry viewer, such as Arize Phoenix or Jaeger.

### 8.2 Pause, edit and replay: the VS Code debugger with LangGraph

Tracing is **after the fact**. To stop a run, change something and continue, use breakpoints in your node functions plus LangGraph's state APIs (`interrupt_before`, `get_state`, `update_state`, `invoke(None, config)`). See [Debugging with LangSmith Studio §6](Debugging%20with%20LangSmith%20Studio.md#6-under-the-hood-the-same-debugging-in-code).

### 8.3 Cloud or local: which to use when

| | Local (Foundry Toolkit / VS Code) | Cloud (Application Insights / Foundry) |
|---|---|---|
| Where data goes | Stays on your machine | Your Azure subscription |
| Best for | Developing, sensitive test data | Shared debugging, production monitoring, history, KQL, alerts |
| Team access | Only you | Anyone with access to the resource |
| Cost | Free | Application Insights ingestion (per GB) |

---

## 9. Storing traces in Cosmos DB

`AzureAIOpenTelemetryTracer` only creates standard OpenTelemetry **spans**. Application Insights is just the **default destination**, so you can send the same spans to other stores too. There is **no ready-made Cosmos DB exporter**: the Azure exporters in the OpenTelemetry Collector are Azure Monitor, Azure Data Explorer and Blob Storage. For Cosmos DB you write a small **custom exporter**, which can run **alongside** Application Insights.

```mermaid
flowchart LR
    T[AzureAIOpenTelemetryTracer<br/>+ your spans + Azure SDK spans] --> P[OpenTelemetry<br/>TracerProvider]
    P --> AM[Azure Monitor exporter] --> AI[(Application Insights<br/>debugging UI, KQL, alerts)]
    P --> CE[CosmosSpanExporter] --> C[(Cosmos DB<br/>traces your app reads)]
```

### 9.1 When to use which store

| Store | Good for | Downside |
|---|---|---|
| **Application Insights** (default) | The Agents view, end-to-end timeline, KQL, alerts | Fixed schema. Your app can't easily read the traces back |
| **Cosmos DB** (custom exporter) | Your **app** reads the traces: showing support staff "sources used", linking traces to user feedback you already keep in Cosmos, retention per item (TTL), long-term storage | No trace UI, so you build queries and screens yourself. Every span is a paid write, and items are capped at 2 MB |
| **Azure Data Explorer / Fabric** | Heavy analytics over millions of traces. The OpenTelemetry Collector has an official exporter for it | One more service to run |
| **Blob Storage** | Cheap long-term archive (Collector exporter) | Not queryable on its own |

A common setup: **Application Insights for debugging, plus Cosmos DB** for the traces your application uses.

> **Traces vs. conversation:** this section stores **traces**: what happened, with timings. If what you want in Cosmos DB is the **conversation** itself (messages and graph state, so a chat can continue), that's a **checkpointer** or chat history instead. See [Agent memory](Agent%20memory.md).

### 9.2 Create the container once

Use `/traceId` as the partition key, so all spans of one request sit together and reading a whole trace is cheap. Turn on TTL so old traces delete themselves:

```bash
az cosmosdb sql container create -g <rg> -a <cosmos-account> -d observability -n traces \
  --partition-key-path /traceId --ttl 2592000          # default TTL: 30 days
```

Create it with the CLI, Bicep or the portal: with Entra ID authentication, the data-plane SDK **can't** create databases or containers. The app's identity needs the **Cosmos DB Built-in Data Contributor** role to write items.

### 9.3 The exporter: one span becomes one Cosmos item

```python
from datetime import datetime, timezone
from typing import Sequence
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

class CosmosSpanExporter(SpanExporter):
    """Writes every finished span as one JSON item into a Cosmos DB container (partition key /traceId)."""

    def __init__(self, container, ttl_seconds: int | None = 30 * 24 * 3600, max_value_chars: int = 50_000):
        self.container = container
        self.ttl = ttl_seconds
        self.max_value_chars = max_value_chars      # Cosmos items are limited to 2 MB

    def _clip(self, v):
        return v[: self.max_value_chars] + "…[truncated]" if isinstance(v, str) and len(v) > self.max_value_chars else v

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            for s in spans:
                attrs = {k: self._clip(v) for k, v in (s.attributes or {}).items()}
                item = {
                    "id": format(s.context.span_id, "016x"),
                    "traceId": format(s.context.trace_id, "032x"),          # partition key
                    "parentId": format(s.parent.span_id, "016x") if s.parent else None,
                    "name": s.name,
                    "operation": attrs.get("gen_ai.operation.name"),         # invoke_agent / chat / execute_tool
                    "conversationId": attrs.get("gen_ai.conversation.id"),
                    "start": datetime.fromtimestamp(s.start_time / 1e9, timezone.utc).isoformat(),
                    "durationMs": round((s.end_time - s.start_time) / 1e6, 2),
                    "status": s.status.status_code.name,
                    "attributes": attrs,
                }
                if self.ttl:
                    item["ttl"] = self.ttl                                   # auto-delete after N seconds
                self.container.upsert_item(item)
            return SpanExportResult.SUCCESS
        except Exception:
            return SpanExportResult.FAILURE                                  # drop the batch, never crash the app

    def shutdown(self) -> None:
        pass
```

- **`id` = span ID and `traceId` = trace ID:** these are the same IDs Application Insights shows as `id` / `operation_Id`, so you can move between the two stores.
- **`operation` and `conversationId`** are copied to the top level so they're easy to filter on. Everything else stays under `attributes` with its original `gen_ai.*` name.
- **`_clip`** keeps huge values (many retrieved chunks, `trace_state`) under Cosmos DB's 2 MB item limit.

### 9.4 Plug it in

**Application Insights and Cosmos DB together:** call `configure_azure_monitor` yourself and add the Cosmos exporter as an extra span processor. Then tell the tracer not to configure Azure Monitor a second time:

```python
import os
from azure.cosmos import CosmosClient
from azure.identity import DefaultAzureCredential
from azure.monitor.opentelemetry import configure_azure_monitor
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from langchain_azure_ai.callbacks.tracers import AzureAIOpenTelemetryTracer

container = (CosmosClient(os.environ["COSMOS_ENDPOINT"], credential=DefaultAzureCredential())
             .get_database_client("observability")
             .get_container_client("traces"))

configure_azure_monitor(                                                   # → Application Insights
    connection_string=os.environ["APPLICATION_INSIGHTS_CONNECTION_STRING"],
    span_processors=[BatchSpanProcessor(CosmosSpanExporter(container))],   # → + Cosmos DB
)

tracer = AzureAIOpenTelemetryTracer(
    auto_configure_azure_monitor=False,      # already configured above
    agent_id="support-rag-bot",
    trace_all_langgraph_nodes=True,
)
```

**Cosmos DB only:** use your own provider, as in §8.1:

```python
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(CosmosSpanExporter(container)))
trace.set_tracer_provider(provider)

tracer = AzureAIOpenTelemetryTracer(auto_configure_azure_monitor=False, agent_id="support-rag-bot",
                                    trace_all_langgraph_nodes=True)
```

The graph code doesn't change: still `config={"callbacks": [tracer]}`, with the parent span from §4.3. `BatchSpanProcessor` writes in the background, so the user's request doesn't wait for Cosmos DB.

### 9.5 What gets stored

One ReAct RAG request (question → `search_docs` → answer) wrote **10 items, all with the same `traceId`**:

```text
chat_request                  op=None          conv=None      ← your parent span (§4.3)
invoke_agent …                op=invoke_agent  conv=user-42   ← graph run
invoke_agent agent            op=invoke_agent  conv=user-42
chat                          op=chat          conv=user-42   ← LLM decides to call the tool
invoke_agent tools_condition  op=invoke_agent  conv=user-42
invoke_agent tools            op=invoke_agent  conv=user-42
execute_tool search_docs      op=execute_tool  conv=user-42   ← tool call
invoke_agent agent            op=invoke_agent  conv=user-42
chat                          op=chat          conv=user-42   ← LLM writes the answer
invoke_agent tools_condition  op=invoke_agent  conv=user-42
```

The `execute_tool` item:

```json
{
  "id": "96667436878032cf",
  "traceId": "02e78f463dd61e4a950f1e820669c854",
  "parentId": "5a644b8f2566b457",
  "name": "execute_tool search_docs",
  "operation": "execute_tool",
  "conversationId": "user-42",
  "start": "2026-11-28T18:39:27.431280+00:00",
  "durationMs": 0.24,
  "status": "OK",
  "ttl": 2592000,
  "attributes": {
    "gen_ai.tool.name": "search_docs",
    "gen_ai.tool.description": "Search the knowledge base.",
    "gen_ai.tool.call.id": "c1",
    "gen_ai.tool.call.arguments": "{\"query\": \"reset password\"}",
    "gen_ai.tool.call.result": "{\"name\": \"search_docs\", \"tool_call_id\": \"c1\", \"content\": \"[Doc A, p.3] Go to Settings > Security.\"}"
  }
}
```

With the retriever from §5.2, the retriever item also carries `gen_ai.retriever.query` and `gen_ai.retriever.results`, including the search scores.

### 9.6 Query the traces

Attribute names contain dots, so use bracket syntax: `c.attributes["gen_ai.tool.call.arguments"]`.

```python
# 1. One whole request, in order (single partition: cheap)
spans = container.query_items(
    query="SELECT c.name, c.operation, c.durationMs, c.attributes FROM c WHERE c.traceId = @t ORDER BY c.start",
    parameters=[{"name": "@t", "value": trace_id}],
    partition_key=trace_id,
)

# 2. Every tool call in one conversation (crosses partitions)
tool_calls = container.query_items(
    query="""SELECT c.start, c.attributes["gen_ai.tool.call.arguments"] AS args,
                    c.attributes["gen_ai.tool.call.result"] AS result
             FROM c WHERE c.conversationId = @conv AND c.operation = 'execute_tool'
             ORDER BY c.start""",
    parameters=[{"name": "@conv", "value": "user-42"}],
    enable_cross_partition_query=True,
)

# 3. What was retrieved for a request: e.g. to show "sources used" in a support UI
retrievals = container.query_items(
    query="""SELECT c.attributes["gen_ai.retriever.query"] AS query,
                    c.attributes["gen_ai.retriever.results"] AS results
             FROM c WHERE c.traceId = @t AND c.attributes["gen_ai.tool.type"] = 'retriever'""",
    parameters=[{"name": "@t", "value": trace_id}],
    partition_key=trace_id,
)
```

To find the `trace_id` for a request, read it from the parent span in §4.3: `format(span.get_span_context().trace_id, "032x")`. Store it next to the answer, or with the user's thumbs-up/down feedback, so you can jump from a complaint straight to its trace.

### 9.7 Things to watch

| Topic | What to know |
|---|---|
| **Cost** | Every span is one write: about 10 per request in the example above, more for longer ReAct loops. Big content (chunks, state) costs more RU per write |
| **Item size** | 2 MB maximum. `_clip` truncates long values. Lower `max_value_chars` if writes fail |
| **Retention** | Each item carries `ttl`. The container needs TTL turned on (`--ttl` in §9.2) for it to take effect |
| **Partition key** | `/traceId` makes "show me this request" cheap. Queries by conversation or time scan across partitions, which is fine at moderate volume. For heavy analytics, use Azure Data Explorer |
| **Failures** | If Cosmos DB is unreachable, `export` returns `FAILURE` and that batch is dropped. The app keeps working, and Application Insights still gets its copy |
| **Privacy** | Same content as Application Insights (§10): prompts, chunks, tool arguments. Restrict access to the container, and use `enable_content_recording=False` if needed |

---

## 10. Privacy, cost and production tips

- **Content recording is ON by default.** Prompts, user messages, retrieved chunks, and tool arguments and results are all stored in Application Insights. It stays in **your** tenant, but anyone with access to that resource can read it. Restrict access, set retention, and consider `enable_content_recording=False` in production. Without content you keep the structure, timings and tokens.
- **Cost:** Application Insights charges **per GB ingested**. Retrieved chunks and `trace_state=True` make spans big. Use sampling in production, and use `trace_state` and `debug` only while investigating.
- **Large values:** very long attributes, such as many big chunks, may be cut off in Application Insights. Keep `k` and chunk sizes reasonable.
- **Traces appear after a short delay** (usually a few minutes), not instantly.
- **Never put secrets in the graph state** if you use `trace_state=True`.
- **Turn `debug` off** in the search retriever for normal production traffic.

---

## Summary

| Goal | Code / place |
|---|---|
| Trace every step | `AzureAIOpenTelemetryTracer(project_endpoint=..., trace_all_langgraph_nodes=True)` → `config={"callbacks": [tracer]}` |
| One trace per request, including Azure SDK calls | `with trace.get_tracer(...).start_as_current_span("chat_request"): graph.invoke(...)` |
| See search scores in the trace | A retriever that copies `@search.score`, `@search.reranker_score` and `debug` subscores into metadata (§5.2) |
| Explain the ranking | `client.search(..., debug="all")` or Search Explorer with `"debug": "all"` |
| Check ingestion | Chunk statistics, `get_document_count()`, exact-phrase searches |
| Evaluate tool calling | `messages_to_foundry_format` + `FoundryEvaluatorSuite` (`builtin.tool_call_accuracy`, …) |
| View locally | Foundry Toolkit collector + `OTLPSpanExporter` + `auto_configure_azure_monitor=False` |
| View in Azure | App Insights → **Agents (Preview)**, Transaction search, KQL on `dependencies` |
| Store traces in Cosmos DB | `CosmosSpanExporter` (§9.3) + `configure_azure_monitor(span_processors=[BatchSpanProcessor(...)])` + `auto_configure_azure_monitor=False` |

## Key takeaways

- One tracer covers the **whole request**: input, each node, every LLM decision with its tool calls, tool arguments and results, retrieved chunks, generation, tokens and timings. It works the same for a simple RAG chain and a ReAct loop.
- Retrieval appears in the trace **only if it goes through LangChain**, such as a retriever or a `@tool`. Direct SDK calls show only as timings.
- Your own spans and Azure SDK spans **don't join the LangGraph trace by themselves**. Wrap each request in a parent span.
- LangChain's Azure Search retriever **drops scores**. Keep them, along with the `debug` subscores (keyword vs vector, reranker), in the metadata to see **why** something ranked where it did.
- Ingestion isn't traced: check chunks before upload and the index after.
- Tracing explains one request. **Evaluators** (`tool_call_accuracy`, `groundedness`, …) tell you if it's right across many.
- Content recording is on by default and Application Insights bills per GB. Decide what to record in production.
- Spans can go to **more than one store**. There's no ready-made Cosmos DB exporter, but a small custom one (partition key `/traceId`, TTL, clipped values) sends the same traces to Cosmos DB next to Application Insights, for traces your **app** needs to read.

> **How this was checked:** I ran the code on Python 3.14 with `langchain-azure-ai` 1.4.1, `azure-search-documents` 12.1.0, `azure-core` 1.41 and `langgraph` 1.2.24. The tracer's spans were captured with an in-memory OpenTelemetry exporter. The search retriever ran against a local fake Azure AI Search endpoint that returned real-shaped JSON, so the real `SearchClient` parsed it. That confirmed the span tree in §4.4, the scores in the retriever span, that `debug` is sent, that custom and SDK spans only join through a parent span, and the converter output in §7.1. The Cosmos DB exporter (§9) ran together with `configure_azure_monitor(span_processors=...)` against a stand-in container: 10 items, one `traceId`, with the shape shown in §9.5. The LLM was scripted. **Not run here** (no Azure access): the export to Application Insights, the KQL queries, the Foundry evaluator calls, the Foundry Toolkit collector, and writes and queries against a real Cosmos DB account.

**Sources** (read 2026-11-28): Microsoft Learn, [Trace LangChain and LangGraph apps with Foundry and Azure Monitor](https://learn.microsoft.com/en-us/azure/foundry/how-to/develop/langchain-traces), [Hybrid search scoring (RRF)](https://learn.microsoft.com/en-us/azure/search/hybrid-search-ranking), [Create a hybrid query](https://learn.microsoft.com/en-us/azure/search/hybrid-search-how-to-query), [Search Documents REST API 2026-04-01](https://learn.microsoft.com/en-us/rest/api/searchservice/documents/search-post?view=rest-searchservice-2026-04-01), [Agent evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/agent-evaluators), [Built-in evaluators](https://learn.microsoft.com/en-us/azure/foundry/concepts/built-in-evaluators), [Tracing in Foundry Toolkit](https://code.visualstudio.com/docs/intelligentapps/tracing), [Azure Cosmos DB SDK observability](https://learn.microsoft.com/en-us/azure/cosmos-db/sdk-observability); [langchain-azure on GitHub](https://github.com/langchain-ai/langchain-azure/tree/main/libs/azure-ai); [OpenTelemetry Registry (Azure exporters)](https://opentelemetry.io/ecosystem/registry/?component=&language=&s=azure).

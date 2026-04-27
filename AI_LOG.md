# AI_LOG.md

> This file documents how I used AI tools during this assignment, per the BYLD Wealth requirement.
> Written with honesty about what worked, what didn't, and where I overrode AI suggestions.

---

## Tools Used

- **Local Ollama (`qwen3:8b` or `llama3`)** — Primary LLM for the RAG system (running locally, zero cost)
- **Antigravity (Google DeepMind)** — Used for code scaffolding and review
- **Sentence Transformers (open-source)** — MiniLM-L6-v2 for embeddings (no AI generation, just a pre-trained model)

---

## Significant Prompts

### Prompt 1: Variant C agent architecture
> "Design a 4-step multi-step agent pipeline for the question 'what news is most likely to affect my portfolio this week?' that retrieves news, cross-references with holdings, ranks by exposure, and returns a typed Pydantic response."

**What AI produced:** A general outline with LangChain's `AgentExecutor` and custom tools.

**What I kept:** The 4-step structure (RETRIEVE → CROSS-REF → RANK → RETURN) is solid and I kept it exactly.

**What I rejected:** The LangChain `AgentExecutor` approach. I don't use LangChain in this project — I want every retrieval step to be visible without framework magic. I implemented the 4 steps as explicit Python functions in `multi_step.py` so a reviewer can read exactly what happens.

---

### Prompt 2: Preventing LLM arithmetic
> "How do I prevent the LLM from making arithmetic errors when computing portfolio P&L and weighted risk scores?"

**What AI produced:** Suggested having the LLM output a formula and then execute it.

**What I kept:** The insight that the LLM should not do arithmetic. I took this further: in `portfolio_tools.py`, ALL numeric computations (P&L, weights, market values) are pure Python. In `multi_step.py`, `weighted_risk_score` is always recomputed from Python after the LLM returns `impact_score` and `exposure_weight_pct`.

**What I rejected:** The "formula + execute" approach is unnecessarily complex. Just don't ask the LLM for numbers you can compute yourself.

---

### Prompt 3: Structured output via JSON mode
> "How do I get a local Ollama model to reliably return strict JSON arrays and objects without wrapping them in markdown text or omitting brackets?"

**What AI produced:** Suggested using an explicit system instruction requesting only JSON, and then building a robust parsing function in Python that searches for `{` or `[` within the raw output.

**What I kept:** Both the strict instruction ("IMPORTANT: Your entire response MUST be valid JSON only...") and the robust parser (`raw[start:end]`) are implemented in `ollama_client.py`.

**What I rejected:** Relying purely on the LLM to follow the instructions flawlessly. Smaller models (like 8B parameter models) often slip up and include conversational text. The robust parser guarantees the app won't crash even if the LLM hallucinates a wrapper.

---

### Prompt 4: FAISS index design for small corpus
> "Should I use IndexFlatIP, IVF, or HNSW for a corpus of ~50 chunks?"

**What AI produced:** Suggested HNSW for production-quality retrieval at any scale.

**What I kept:** The explanation that HNSW is approximate, not exact, and that IndexFlatIP (brute force) is actually faster and exact for N < 1000.

**What I rejected:** HNSW is overkill and introduces approximation error for a corpus this small. I use IndexFlatIP on unit-normalized vectors (= exact cosine similarity) because it's simpler, faster, and correct. I documented this decision in `store.py`.

---

### Prompt 5: News retrieval discrimination
> "How do I make sure the RAG system doesn't accidentally attribute Adani news to portfolio holdings?"

**What AI produced:** Suggested metadata filtering on ticker fields.

**What I kept:** The idea of explicit ticker extraction and filtering in STEP 2 of the multi-step agent. The `non_portfolio_news_filtered` field in `NewsImpactReport` is a direct result of this.

**What I rejected:** Using the LLM to decide which news is relevant to which holding. This is a classification task that pure Python can do correctly (set intersection) without LLM cost or hallucination risk.

---

### Prompt 6: Eval harness design
> "Design 5 eval test cases that test different failure modes of the RAG system."

**What AI produced:** Generic test cases (what is my portfolio worth, what are my top holdings, etc.).

**What I kept:** The structure of having `expected_facts` as a list of strings to check.

**What I rejected:** The generic test cases. I designed my own to test actual failure modes:
- tc01 tests structured output correctness (AllocationBreakdown with typed weights)
- tc02 tests the Variant C multi-step trace specifically
- tc03 tests that numeric P&L comes from data not LLM generation
- tc04 tests glossary retrieval discrimination
- tc05 tests SGB-specific retrieval (a tricky case — SGB is a bond, gold, AND a government security simultaneously)

---

## A Bug Your AI Introduced

**The bug:** When I first asked for the JSON parsing logic for Ollama, the AI suggested finding the first `{` and the last `}` to extract the JSON. This worked great for single objects, but completely failed for the News Impact Report because the LLM was returning a JSON *Array* (`[...]`), so the parser returned an empty string!

**How I caught it:** I tested with `make run QUERY="what news is most likely to affect my portfolio this week?"` and it kept returning 0 items with a `JSONDecodeError` because the output was an array, not a dictionary.

**Lesson:** Always account for both JSON dictionaries and JSON arrays when writing robust parsing logic. I fixed it by updating the code to check for `[` and `]` wrappers as well.

---

## A Design Choice I Made Against AI Suggestion

**The suggestion:** Use keyword-based routing but have a "fallback LLM classifier" — pass the query to the LLM to classify if the regex doesn't match.

**What I did instead:** Pure regex routing with no LLM fallback. If the regex doesn't match, it routes to "general" and does a standard RAG answer.

**Why:** The LLM fallback adds latency and cost to every ambiguous query. More importantly, it makes the routing behavior non-deterministic and hard to test. With pure regex routing, I can write a unit test that guarantees "p&l" → pnl route. With LLM routing, I can't. For a system where correctness of routing affects which Pydantic model is returned (a type-level decision), determinism matters more than coverage.

**The documented tradeoff:** I acknowledge in README.md that some queries will be misrouted (e.g., "what news affects my Reliance returns?" → news_impact instead of pnl). This is acceptable for a demo; a production system would use LLM routing with caching.

---

## Time Split

| Activity | Approx % |
|----------|-----------|
| Design & planning (architecture, data model, response types) | 25% |
| Building the data (portfolio.json, 23 news articles, glossary) | 20% |
| Core code (RAG layer, Ollama client, Pydantic models) | 25% |
| Variant C multi-step agent | 15% |
| Eval harness + debugging | 10% |
| README + AI_LOG | 5% |

Total wall-clock time: approximately 10 hours over 3 days.
The data creation took longer than expected — writing 23 realistic news articles with correct financial terminology and ticker references required research and careful framing.

# Vectorless RAG: concepts guide

Read this alongside [vectorless_rag.ipynb](vectorless_rag.ipynb), which builds everything described here over the files in `data/`.

## 1. What "vectorless" means

RAG has three steps: **Retrieve → Augment → Generate**. Only the first step changes.

| | Vector RAG (what you built in `pdf_loader.ipynb` and `src/`) | Vectorless RAG |
|---|---|---|
| How text is stored | Chunks turned into embeddings in a vector DB | Plain text, a keyword index, or a tree/table of contents |
| How retrieval works | Nearest vectors to the question's vector | Matching words, or an LLM *reasoning* about where to look |
| Augment + Generate | Same | Same |

So vectorless RAG means retrieval **without embeddings and without a vector database**. It is still RAG: the LLM still answers from retrieved text.

## 2. Why people avoid vectors

You saw each of these problems in this repo:

| Problem with vector retrieval | What you saw |
|---|---|
| **Weak on exact terms, names, codes** | "What is FAISS used for?" scored only 0.21 with MiniLM |
| **Chunking breaks ideas apart** | The "RAG pipeline" page was cut in half at `chunk_size=300`, so the answer was partly wrong |
| **Similar ≠ relevant** | Vector search returned `machine_learning.txt` for "How does GSLV satellite work?". It **always** returns something |
| **Opaque** | A score of 0.45 doesn't tell you *why* a chunk was chosen |
| **Extra infrastructure** | An embedding model, a vector DB, re-indexing when the model changes |

Vectorless RAG doesn't make these problems vanish; it trades them for different ones (section 6).

## 3. The families of vectorless retrieval

### A. Keyword (lexical) search: BM25, TF-IDF (Part A of the notebook)
Rank text by **shared words**, weighting rare words higher. This is how search engines worked before embeddings, and it's still everywhere: Elasticsearch, OpenSearch, Typesense (installed in this repo), SQLite FTS5 and Postgres full-text search.

### B. Reasoning-based tree search (Part B of the notebook)
Build a **table of contents** (a tree of documents → sections) with short LLM-written summaries. At question time, an **LLM navigates the tree** like a person flipping through a book. This is the approach usually meant by "vectorless RAG" today. Projects such as PageIndex popularized it for long, structured documents like financial reports, legal contracts and manuals.

### C. Structured retrieval (not in the notebook)
When data lives in tables or graphs, let the LLM **write a query**:
- **Text-to-SQL**: the LLM writes SQL against a database ("total sales in March?").
- **Knowledge graphs**: entities and relationships, queried with Cypher or similar.
- **APIs**: the retriever is just a tool call (weather, stock price, ticket lookup).

### D. Agentic search (not in the notebook)
Give an agent tools like `list_files`, `grep` and `read_file` and let it search iteratively. Coding assistants find code in a repository this way. It's the LangGraph/agents material from the course applied to retrieval.

### E. Long-context stuffing (not in the notebook)
If all your documents fit in the model's context window, skip retrieval and send everything. It's simple and nothing gets missed, but it's expensive per question and quality drops as the context gets very long. Your sample data (about 5,000 characters) would fit easily; a real document library would not.

## 4. Keyword search in depth (BM25)

| Concept | Meaning | In the notebook |
|---|---|---|
| **Tokenization** | Split text into lowercase words | `tokenize("What is FAISS used for?")` → `['faiss', 'used']` |
| **Stopwords** | Very common words with no signal ("the", "is", "what") are removed | `STOPWORDS` |
| **Term frequency (TF)** | More mentions of a word → more likely about it, with diminishing returns controlled by `k1` | `self.term_freqs` |
| **Inverse document frequency (IDF)** | **Rare words count more.** A word in 2 of 11 sections beats one in 9 of 11 | `IDF('python') = 2.08` vs `IDF('data') = 0.98` |
| **Length normalization** | Long sections get a small penalty, controlled by `b` | `length_norm` |
| **Inverted index** | A map from each word to the sections containing it, which makes search fast on millions of documents | the `doc_freq` counting is the core of it |

**Strengths:** instant, free, no LLM or GPU, exact matches on names, IDs and error codes, and explainable (you see the `matched words`).

**Weaknesses:**
- **Vocabulary mismatch:** "kinds of ML" vs "Types of Machine Learning" share no words, so BM25 finds nothing.
- **No sense of meaning:** "making things up" never matches "hallucinations".
- **Can't tell which word matters:** in "What is FAISS **used** for?", "used" was as rare as "FAISS", so the Python file won.
- **No word forms:** "represents" ≠ "representation". *Stemming* (cutting words to their root) is the usual fix.

## 5. Reasoning-based tree search in depth

| Concept | Meaning | In the notebook |
|---|---|---|
| **Structure-preserving sections** | Keep the document's own units (chapters, pages, headings) instead of fixed-size chunks | `load_sections()`: one section per PDF page |
| **Tree index** | Library → documents → sections, like a table of contents | `build_tree()` |
| **Node summaries** | Each node gets a short LLM summary; parent summaries are built from their children (*bottom-up*) | `summarize()` |
| **LLM navigation** | Top-down: pick documents, then sections inside them | `navigate()` |
| **Structured output** | The LLM returns `Selection(reasoning, ids)`, a Python object, not free text | `with_structured_output` |
| **Navigation trail** | The reasoning at every step, recorded so you can see *why* | `trail` |
| **Abstaining** | The LLM can pick nothing and say why | "GSLV" → `picked []` |

**Strengths:** understands meaning ("kinds of ML" → Machine Learning Basics), uses the document's structure, keeps whole sections intact, explains its choices, and declines when nothing is relevant.

**Weaknesses:**
- **The lossy summary problem:** the LLM only sees summaries. The Python summary dropped "created by Guido van Rossum", and the first version of the navigator rejected the right section. The notebook explains the fix.
- **Cost and latency:** about 16 LLM calls to build the tree, and 2–3 more per question. Vector search needs **zero** LLM calls to retrieve.
- **Scale:** listing 10,000 documents in a prompt doesn't work. Large libraries need deeper trees or a keyword/vector pre-filter.
- **Non-deterministic:** the same question can take a slightly different path.

## 6. Comparison on your data

Top result for each question, from Part C of the notebook:

| Question | BM25 | Vector (MiniLM) | Tree (LLM) |
|---|---|---|---|
| Who created Python? | ✅ | ✅ (0.70) | ✅ |
| What is FAISS used for? | ❌ Python file | ✅ but weak (0.21) | ✅ |
| What are the kinds of ML? | ❌ nothing | ✅ (0.31) | ✅ |
| How do models avoid making things up? | ❌ wrong file | ✅ (0.45) | ✅ |
| How does GSLV satellite work? | ✅ nothing | ❌ returns a file (0.18) | ✅ nothing, with a reason |

| | BM25 | Vector | Tree (LLM) |
|---|---|---|---|
| Cost to retrieve | Free | Free after indexing | 2–3 LLM calls |
| Speed | Fastest | Fast | Slowest (seconds) |
| Understands meaning | No | Yes | Yes, best |
| Exact names/codes | Best | Weak | Good |
| Explains its choice | Matched words | No (just a score) | Yes, in words |
| Scales to millions of docs | Yes | Yes | No, not alone |

## 7. When to use what

- **BM25:** exact terms matter (product codes, error messages, legal citations, names), or you need speed at large scale.
- **Vector:** many documents, questions phrased differently from the text, and you need speed.
- **Tree search:** a few long, well-structured documents (reports, manuals, contracts), where accuracy and explainability matter more than cost.
- **Text-to-SQL or graphs:** the data is already structured.
- **Hybrid (most production systems):** combine methods. For example:
  - run BM25 **and** vector search, then merge the two ranked lists (a common method is **Reciprocal Rank Fusion**)
  - use BM25 or vectors to shortlist about 20 sections, then let an LLM pick the best (**re-ranking**)

## 8. Glossary

- **Lexical search:** matching on words, as opposed to meaning.
- **Semantic search:** matching on meaning, usually with embeddings.
- **Vocabulary mismatch:** the question and the document use different words for the same thing.
- **Inverted index:** word → list of documents containing it. The data structure behind keyword search.
- **TF / IDF:** how often a word appears in a document / how rare it is across all documents.
- **Stemming:** reducing words to a root ("running" → "run") so different forms match.
- **Tree index:** a hierarchical table of contents with summaries, used for LLM navigation.
- **Re-ranking:** a second, smarter pass that reorders a shortlist of results.
- **Hybrid search:** combining keyword and vector (or LLM) retrieval.
- **Abstain:** returning "not found" instead of the closest but wrong match.

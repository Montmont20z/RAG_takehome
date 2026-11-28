
# RAG Take-Home Project

A small Retrieval-Augmented Generation (RAG) pipeline that answers questions using a local knowledge base. It loads documents, splits them into chunks, builds a lexical retrieval index, retrieves relevant context for each question, and uses the local **Qwen2.5:3B** model through Ollama to generate structured answers with citations.

The main objective is not to build a production-scale search platform. It is to demonstrate the core stages of a practical RAG system in a way that is understandable, inspectable, and testable.

## Project Structure

```text
.
├── docs/                         # Knowledge base documents
├── artifacts/                    # Intermediate and final pipeline outputs
├── run.py                        # Main pipeline execution script
├── constants.py                  # Pipeline configuration
├── questions.json                # Questions to answer
├── requirements.txt              # Python dependencies
├── README.md
└── test_*.py                      # Test scripts
```

## Architecture

```mermaid
flowchart TD
    A([Start]) --> B[Load documents from docs/]
    B --> C[Split documents into overlapping character chunks]
    C --> D[Build BM25 retrieval index]
    D --> E[Load questions]
    E --> F[Retrieve top 3 chunks per question]
    F --> G[Build prompt with question and retrieved context]
    G --> H[Generate structured answer with Qwen2.5:3B]
    H --> I[Validate answer structure and citations]
    I --> J[Store per-question and final results]
    J --> K{More questions?}
    K -- Yes --> F
    K -- No --> L[Export artifacts]
    L --> M([Complete])
```

For a question with insufficient or no retrieved evidence, the generation instructions require an explicit unsupported response instead of an answer based on the model's general knowledge.

## Pipeline Overview

1. **Document loading** — Reads the knowledge-base files from `docs/` and records document metadata.
2. **Chunking** — Divides each document into fixed-size character windows with an overlap between adjacent chunks.
3. **Indexing** — Builds an inverted index containing term-frequency information and the statistics required by the BM25 scoring step.
4. **Retrieval** — Scores candidate chunks against each question and selects the top 3 results.
5. **Answer generation** — Sends the question and retrieved text to the local Qwen2.5:3B model with instructions to answer only from the supplied context and return a defined JSON structure.
6. **Citation validation** — Checks citation references and basic answer-to-source term overlap, as well as the supported/unsupported citation rules.
7. **Artifact export** — Writes intermediate data, model-call logs, validation results, and final answers to `artifacts/`.

## Design Decisions and Trade-offs

### 1. Retrieval: TF-IDF vs. BM25 vs. Embeddings

Retrieval decides which pieces of the knowledge base are provided to the language model. Poor retrieval can cause a correct model to produce an incomplete or unsupported answer, so this stage is important independently of answer generation.

| Approach | How it works | Advantages | Limitations |
|---|---|---|---|
| **TF-IDF** | Weights terms using their frequency in a document and rarity across the collection. Documents are ranked by vector similarity, commonly cosine similarity. | Simple, transparent, inexpensive, and effective for queries that share vocabulary with the source text. | In a basic implementation, it does not use BM25’s explicit term-frequency saturation and length-normalization formula. Vector normalization can reduce some length effects, but it behaves differently. It is still lexical and can miss synonyms or paraphrases. |
| **BM25** | A lexical ranking function that combines inverse document frequency with a term-frequency saturation factor and document-length normalization. | Usually a stronger baseline for document search than raw TF-IDF. Repeated terms have diminishing returns, and long chunks are normalized so they are not automatically favoured just for containing more words. | Still relies on term overlap. A question phrased differently from the source can receive a low score even when the source contains the correct information. |
| **Embedding retrieval** | Converts questions and chunks into dense vectors, then ranks chunks by vector similarity. | Can retrieve semantically related text even when the exact terms differ. Helpful for paraphrases, synonyms, and natural-language questions. | Requires an embedding model, vector storage or indexing, and additional compute. Similarity does not guarantee that a chunk contains the exact fact needed; rare identifiers, product codes, and exact numeric terms may be less reliable. |

**Why BM25 was selected:** This take-home project needs a straightforward, locally executable retrieval stage. BM25 provides a useful improvement over basic term-frequency ranking without introducing a separate embedding model, vector database, or external service. Its inverted-index structure is also relatively easy to inspect and debug. For a small documentation knowledge base, this is a reasonable balance between retrieval quality, implementation complexity, and runtime cost.

The trade-off is that retrieval is based on lexical similarity, not semantic understanding. For example, a question using a synonym that never appears in the source may fail to retrieve the relevant chunk. A future version could combine BM25 with dense embeddings in a **hybrid retrieval** step, then rerank the combined candidates.

### 2. Character-based Chunking and Overlap

The `chunk_documents()` method uses a fixed `CHUNK_SIZE_CHAR` rather than splitting documents by words or model tokens. Adjacent chunks share a configurable `CHUNK_OVERLAP_CHAR` region.

**Why character-based chunking was selected:**

- It is simple to implement and easy to understand.
- The chunk size and step size are explicit configuration values.
- It avoids introducing a tokenizer dependency just to split documents.
- It is a practical baseline for the scope of the take-home task, which asks for a simple chunking implementation.

The overlap helps preserve context around chunk boundaries. Without overlap, a sentence or a related pair of statements could be split between two chunks. A question might then retrieve only one side of the information, making the evidence incomplete. Overlap gives adjacent chunks a shared region, increasing the chance that a useful piece of context remains available together.

**Trade-offs:** Character counts are not the same as word counts or model-token counts. A fixed character window can cut through a word, sentence, paragraph, or table row. It can also produce chunks with different token counts depending on the text. The overlap reduces boundary-related information loss, but it duplicates some text across chunks, increasing the number of chunks, index size, and the possibility that the top results contain near-duplicate context.

A more advanced chunker could split on paragraph or sentence boundaries, or use the model tokenizer to enforce a token budget. Those approaches may preserve meaning or control prompt size more effectively, but they require more implementation logic and introduce additional dependencies or edge cases.

### 3. System Instructions in `generate_answer()`

The system instruction gives the model a constrained role: answer the question using only the retrieved context, do not fill missing information with general knowledge or assumptions, and return the required JSON structure. It also defines how to abstain when the retrieved text does not support an answer.

The expected unsupported response follows this structure:

```json
{
  "id": 6,
  "answer": "The knowledge base does not provide enough information to answer this.",
  "supported": false,
  "citations": []
}
```

The `id` is the question identifier. The `answer` contains the response or the fixed abstention message. The `supported` field communicates whether the retrieved context supports an answer, and `citations` contains the supporting chunk references.

**Why these instructions were chosen:** A language model has general knowledge from training and may produce a plausible answer even when the knowledge base does not contain the requested fact. That behaviour is undesirable for a document-grounded assistant. Explicit grounding and abstention instructions encourage the model to distinguish between information present in the retrieved context and information it merely knows or guesses. Requiring JSON also makes the response easier for the rest of the Python pipeline to parse, validate, and export.

**Trade-offs:** Strong restrictions can make the model conservative. It may return an unsupported result when the evidence is present but expressed indirectly, split across chunks, or phrased differently from the question. A small model may also misunderstand the instructions, return malformed JSON, or mark an answer as supported when it is not. Prompt instructions influence model behaviour; they do not guarantee factual correctness. This is why the project also performs programmatic validation after generation.

### 4. Citation and Grounding Checks

The generated answer includes chunk references so that a reader can trace the response back to the retrieved knowledge-base text. The current validation approach checks several conditions:

1. **Citation references must resolve to retrieved chunks.** A citation must refer to an actual chunk that was supplied to the model as context; the model should not be able to invent a source identifier and have it accepted.
2. **Supported answers must have citations.** If `supported` is `true`, the response is expected to include at least one citation.
3. **Unsupported answers must not have citations.** If `supported` is `false`, `citations` must be an empty list.
4. **Answer terms are compared with cited chunk terms.** The validator looks for lexical overlap between terms in the generated answer and terms in the cited source text. This is a lightweight check that the cited chunk is related to the answer rather than an unrelated chunk.

**Why this approach was chosen:** These checks are inexpensive, deterministic, and straightforward to test. They catch common structural problems, such as invalid chunk IDs, missing citations on supported answers, citations attached to unsupported answers, and citations with no apparent textual relationship to the answer. They also make the output easier to audit.

**Trade-offs and accuracy caveat:** Term overlap is only a heuristic. A shared word does not prove that the source supports the complete claim. The validator can accept a citation that mentions the same topic but contradicts the answer, omits an important qualifier, or uses the term in a different context. Conversely, a valid paraphrase may use different words and fail the overlap check. Negation, dates, quantities, comparisons, and multi-sentence claims are especially difficult to validate with simple lexical matching.

**Answer accuracy and citation correctness have not been independently verified against a labelled evaluation dataset.** Passing the current validation checks should therefore be interpreted as passing structural and heuristic checks, not as proof that every answer is factually correct or fully entailed by its citations.

A stronger implementation could evaluate claim-level entailment, split answers into individual claims, and use a separate verifier to determine whether each cited chunk supports its corresponding claim. Such a verifier would still need evaluation and should not be treated as infallible.

### 5. Local Model: Qwen2.5:3B

The project uses Qwen2.5:3B locally through Ollama rather than calling a hosted language-model API. This keeps generation within the local environment and avoids requiring an external inference service or API key.

Local inference is expected to be noticeably slower than the deterministic Python stages. Although 3B parameters is relatively small compared with larger language models, it is still a multi-billion-parameter transformer. Prompt processing requires the model to process the question and retrieved context, and text generation is autoregressive: tokens are produced sequentially, with each generated token requiring another model inference step. Longer retrieved context and longer answers increase the amount of work. CPU-only inference, limited memory bandwidth, or a backend without effective GPU acceleration can increase latency further.

The pipeline also processes questions through model generation, which is much more computationally expensive than looking up BM25 scores. The actual runtime depends on the machine, model quantization, Ollama backend, GPU offload, prompt length, and generated answer length. The model is therefore a practical local choice for this exercise, but it is not intended to demonstrate high-throughput inference.

### 6. Top-3 Retrieval

The pipeline sends the top 3 retrieved chunks to the answer-generation step.

This keeps the prompt relatively small, reduces irrelevant context, and limits the work required by the local model. The trade-off is that relevant evidence may rank below the top 3, especially when the question needs multiple pieces of information or retrieval scores are close. Increasing `top_k` can improve the chance of including relevant evidence, but it also increases prompt length, inference latency, and the chance of introducing distracting context. The value should be tuned against a representative evaluation set rather than assumed to be optimal.

### 7. Intermediate Artifacts

The pipeline writes intermediate stages to JSON files rather than keeping the entire process hidden inside one function. This makes it easier to inspect document loading, chunk boundaries, index contents, retrieved results, generated answers, and validation outcomes independently.

The benefit is debuggability and traceability: when an answer is wrong, it is possible to investigate whether the issue came from chunking, retrieval, generation, or validation. The trade-off is additional disk I/O and storage, and the artifact files need to be regenerated when the source documents or configuration change.

## Running the Pipeline

### Prerequisites

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running
- The `qwen2.5:3b` model available locally

### Setup

```bash
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate        # Windows PowerShell

# Install Python dependencies
pip install -r requirements.txt

# Download the model once
ollama pull qwen2.5:3b
```

Ensure the Ollama service is running before executing the pipeline. On systems where Ollama is not already running as a service, start it in a separate terminal:

```bash
ollama serve
```

### Execute

```bash
python3 run.py
```

The pipeline reads documents from `docs/`, processes the questions in `questions.json`, and writes its outputs to `artifacts/`.

## Generated Artifacts

| File | Description |
|---|---|
| `artifacts/documents.json` | Loaded documents and their metadata. |
| `artifacts/chunks.json` | Generated chunks, including their identifiers and character positions. |
| `artifacts/indices.json` | Retrieval index and term-frequency information used for BM25 scoring. |
| `artifacts/retrieval_results.json` | Top retrieved chunks for each question. |
| `artifacts/answers.json` | Model-generated answers and citations. |
| `artifacts/citation_validation.json` | Results of the citation and grounding checks. |
| `artifacts/final_answers.json` | Final combined output for all questions. |
| `artifacts/llm_calls.jsonl` | Log of model requests and responses. |

## Testing

Run the available tests with:

```bash
python3 test_pipeline.py
python3 test_validate_citations.py
```

The tests check pipeline execution, expected artifact generation and structure, and citation-validation behaviour. They do not replace a labelled evaluation of retrieval quality, factual answer accuracy, or citation entailment.

## Limitations

- **Lexical retrieval:** BM25 may miss semantically relevant passages when the question and source use different terminology.
- **Fixed character windows:** Chunk boundaries are not aware of sentences, paragraphs, or token counts.
- **Small local model:** Qwen2.5:3B may produce incomplete answers, malformed output, or incorrect support decisions, and local generation can be slow.
- **Heuristic citation validation:** Structural checks and lexical overlap do not prove that a cited passage entails the answer.
- **Unverified accuracy:** No systematic evaluation has yet established retrieval recall, answer correctness, abstention quality, or citation precision/recall.
- **Throughput:** The current implementation prioritizes clarity and a sequential pipeline over concurrent processing or high-volume serving.

## Potential Improvements

1. **Evaluate retrieval and generation separately.** Build a labelled question-and-evidence set and measure retrieval metrics such as Recall@K and MRR, alongside answer correctness, groundedness, abstention accuracy, and citation precision/recall.
2. **Improve chunking.** Compare character windows with sentence/paragraph-aware chunking or tokenizer-based chunk limits. Tune chunk size and overlap using the evaluation set.
3. **Add hybrid retrieval.** Combine BM25 with dense embedding retrieval to cover both exact keyword matches and semantic matches. A reranker could then reorder the candidate chunks before generation.
4. **Strengthen citation verification.** Validate each answer claim against the cited chunk, including contradictions, negation, numeric values, and qualifiers. Keep the current structural checks as an inexpensive first stage.
5. **Improve output reliability.** Apply strict JSON parsing and schema validation, with a controlled retry or repair path when the model returns an invalid response.
6. **Optimize throughput and latency.** The current sequential implementation can be improved with pipelining, batching independent questions, caching repeated retrieval or model results, and multithreading CPU-bound preprocessing or concurrent requests where the model server has capacity. GPU offload can also accelerate model inference when supported by the hardware and runtime. These changes add complexity and resource contention, so they should be guided by profiling rather than added prematurely.

## Summary

This project deliberately favours a small, understandable RAG implementation over a complex production stack. BM25 provides lightweight lexical retrieval, character-based chunking keeps preprocessing straightforward, a constrained system instruction encourages grounded JSON answers, and citation checks catch basic consistency problems. The main unresolved question is answer quality: it requires a proper evaluation dataset and stronger semantic citation verification before the system can be considered reliably accurate.
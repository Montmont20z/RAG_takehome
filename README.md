Small AI Assitant that retrive data from local storage, injest into LLM to provide answer to users


## Architecture
Raw Document -> Retrive -> LLM -> Answer

Suggested State and State transition

Major Steps
1. Load and Built index
	- load document
	- chunk document
	- index the chunk
2. Load question & answer
	- input question
	- retrieve info
	- create system instruction before prompt
	- combine retrieve info + system instruction
	- inject to LLM
	- Output: answer from LLM + citation 
   

3. Validate 
	- ensure citation integrity
	- Grounding validation (simple numeric validation)






```mermaid
flowchart TD
    A([INIT]) --> B[Load Documents]
    B --> C[DOCUMENTS_LOADED]
    C --> D[Chunk Documents]
    D --> E[CHUNKS_CREATED]
    E --> F[Build Retrieval Index]
    F --> G[INDEX_BUILT]
    G --> H[Load Questions]
    H --> I[QUESTIONS_LOADED]

    I --> J{For Each Question}
    J --> K[Retrieve Top 3 Chunks]
    K --> L[RETRIEVAL_COMPLETE]
    L --> M{Sufficient Evidence?}

    M -->|No| N[Generate Unsupported Answer]
    M -->|Yes| O[Construct Prompt and Call LLM]

    O --> P[ANSWERS_GENERATED]
    N --> P

    P --> Q[Validate Citations and Grounding]
    Q --> R[CITATIONS_VALIDATED]
    R --> J

    J -->|All Questions Processed| S[Export Results]
    S --> T[RESULTS_EXPORTED]
    T --> U[Validate Artifacts and Schemas]
    U --> V[VALIDATION_COMPLETE]
    V --> W([END])

```
```mermaid
stateDiagram-v2
    [*] --> INIT
    INIT --> DOCUMENTS_LOADED : Load Documents
    DOCUMENTS_LOADED --> CHUNKS_CREATED : Chunk Documents
    CHUNKS_CREATED --> INDEX_BUILT : Build Retrieval Index
    INDEX_BUILT --> QUESTIONS_LOADED : Load Questions

    state has_questions <<choice>>
    QUESTIONS_LOADED --> has_questions : Retrive All 
    has_questions --> RETRIEVAL_COMPLETE : [For Each Question] Retrieve Top 3 Chunks
    has_questions --> RESULTS_EXPORTED : [All Questions Processed] Export Results

    state has_evidence <<choice>>
    RETRIEVAL_COMPLETE --> has_evidence
    has_evidence --> ANSWERS_GENERATED : [Sufficient Evidence = Yes] Construct Prompt and Call LLM
    has_evidence --> ANSWERS_GENERATED : [Sufficient Evidence = No] Generate Unsupported Answer

    ANSWERS_GENERATED --> CITATIONS_VALIDATED : Validate Citations and Grounding
    CITATIONS_VALIDATED --> has_questions

    RESULTS_EXPORTED --> VALIDATION_COMPLETE : Validate Artifacts and Schemas
    VALIDATION_COMPLETE --> [*]
```


**CITATIONS_VALIDATED**
- Do the citation exist? 
- Were citation retrieved for this question?
- Do the answer's claims pass the lightweight grounding (numeric test) check?

**VALIDATION_COMPLETE**
- Do all required artifacts exist?
- Is the JSON valid?
- Does every question have exactly one answer?
- Are there at most three retrieved chunks per question?
- Are there any invalid cross-references?
- Did the pipeline finish successfully?


## Design Decision

1. Chunking
	Why do we need chunk???  For split the entire source files into digestible small chunk for LLM, as LLM have small context window, injecting all documents would make LLM more likely to hallucinate. 
	
	Using CHUNK_SIZE_CHAR for deciding how many char in a single chunk. Will update to use counting word next. 
	Use a CHUNK_OVERLAP_CHAR. This is to prevent cases of pipeline read a chunk that has truncated title/footer. Making this larger allow a truncated title/footer less likely to occur, but has the trade off of reading redundant data. Making the pipeline less efficient.  


2. Indexing & Retrieval 
	




## Caching 
Build the documents' index one time and cache it. Any new documents update the index need to be rebuild. If cache is found, use the index in cache. 


### Function for users

1. run.py to run entire documents
2. rebuild_index to run document -> chunk -> index pipeline
3. validate_answer to validate citation
4. validate_artifacts to validate artifacts 


## Design trade off



### Classification & Evaluation 
evaluation base on Recall@k, precision@k


### Implementation plan
1. Document ingestion and JSON export. ✅
2. Chunking and stable chunk IDs. ✅
3. BM25 retrieval and top-three results.⚠️
4. LLM generation with structured output.
5. Citation integrity and numeric grounding validation.⚠️
6. Final artifact export and `validate.py`.
7. README explaining design decisions and limitations.⚠️
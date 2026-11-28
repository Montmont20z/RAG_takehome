from pathlib import Path
from typing import TypedDict
from typing import Final
import constants
import json
import re
from collections import Counter
import math

test_chunks = [
    {
        "chunk_id": "chunk_001",
        "text": "Python Python supports OOP"
    },
    {
        "chunk_id": "chunk_002",
        "text": "Java supports OOP"
    },
    {
        "chunk_id": "chunk_003",
        "text": "Python supports machine learning"
    }
]

class ChunkEntry(TypedDict):
    chunk_id: str
    tf: int

def load_documents(path: str) -> list[dict]:
    folder = Path(path.rstrip("*"))
    allowed_extensions = {".md", ".txt"}
    documents = [] 

    for file_path in sorted(folder.iterdir()):
        # validation 
        if file_path.is_file() and file_path.suffix.lower() in allowed_extensions:
            documents.append({
                "doc_id": f"doc_{len(documents)}",
                "path": str(file_path),
                "text": file_path.read_text(encoding="utf-8"),
            })

    output_path = Path("artifacts/documents.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=2, ensure_ascii=False)
    
    return documents

def chunk_documents(documents : list[dict]) -> list[dict]:
    out : list[dict] = []
    step: int = constants.CHUNK_SIZE_CHAR - constants.CHUNK_OVERLAP_CHAR

    if constants.CHUNK_SIZE_CHAR <= 0:
        raise ValueError("CHUNK_SIZE_CHAR must be positive")
    if constants.CHUNK_OVERLAP_CHAR < 0:
        raise ValueError("CHUNK_SIZE_OVERLAP must be >= 0")
    if step <= 0:
        raise ValueError("CHUNK_SIZE_CHAR must be greater than CHUNK_OVERLAP_CHAR")
    
    # iterate over all item in list
    for document in documents:
        # get the content
        content : str  = document["text"]
        chunks : list[dict] = []

        # split into chunk
        for chunk_index, start in enumerate(range(0, len(content), step)):
            end : int = start + constants.CHUNK_SIZE_CHAR
            chunk: dict = {}
            text : str = content[start:end]
            chunks.append({
                "chunk_id": f"{document["doc_id"]}_chunk_{chunk_index}",
                "doc_id": document["doc_id"],
                "path": document["path"],
                "text": text,
                "start_char": start,
                "end_char": end,
            })

            # exit early so the last chunk wont overlap with second last chunk
            if end >= len(content):
                break

        out.extend(chunks)
        chunks = []

    
    output_path = Path("artifacts/chunks.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(out, file, indent=2, ensure_ascii=False)

    return out


def build_index(chunks: list[dict]) -> dict:
    postings : dict[str, list[ChunkEntry]]= {}
    chunk_lengths: dict[str, int] = {}

    for chunk in chunks:
        # clean up the texts into token
        sentence : str = chunk["text"].lower()
        words : list[str] = re.findall(r"[a-z0-9]+", sentence)
        counts: Counter[str] = Counter(words)

        # Store the number of tokens in this chunk
        chunk_lengths[chunk["chunk_id"]] = len(words)

        for word, tf in counts.items():
            if word not in postings:
                postings[word] = []
            postings[word].append({
                "chunk_id": chunk["chunk_id"], 
                "tf": tf
            })


    document_frequency = {
        term: len(entries)
        for term, entries in postings.items()
    }

    total_chunks: int = len(chunks)
    total_tokens: int = sum(chunk_lengths.values())
    average_chunk_length : float = total_tokens / total_chunks if total_chunks > 0  else 0.0

    out: dict = {
        "postings": postings,
        "total_chunks": total_chunks,
        "document_frequency": document_frequency,
        "chunk_lengths": chunk_lengths,
        "average_chunk_length": average_chunk_length
    }

    output_path = Path("artifacts/indices.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(out, file, indent=2, ensure_ascii=False)

    return out 

def load_questions(path : str) -> list:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
        return data

def retrieve_all(questions: list, index: dict, chunks: list[dict]) -> list[dict]:
    # Build chunk lookup table
    chunk_lookup = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    postings = index["postings"]
    document_frequency = index["document_frequency"]
    chunk_lengths = index["chunk_lengths"]

    total_chunks: int = index["total_chunks"]
    average_chunk_length: float = index["average_chunk_length"]

    K1: Final[float] = 1.5
    B: Final[float] = 0.75
    TOP_K: Final[int] = 3

    results: list[dict] = []

    for question in questions:

        query: str = question["question"].lower()
        query_terms: list[str] = re.findall(r"[a-z0-9]+", query)

        # Remove duplicate query terms
        query_terms = sorted(set(query_terms))

        scores: dict[str, float] = {}

        # Calculate BM25 scores
        for term in query_terms:
             # Skip terms not present in the index
            if term not in postings:
                continue

            df: int = document_frequency[term]

            # IDF
            idf: float = math.log(
                1 + (total_chunks - df + 0.5) / (df + 0.5)
            )

            # Iterate over chunks containing this term
            for entry in postings[term]:

                chunk_id: str = entry["chunk_id"]
                tf: int = entry["tf"]
                dl: int = chunk_lengths[chunk_id]

                # Length normalization
                length_norm: float = (
                    1 - B + B * dl / average_chunk_length
                ) if average_chunk_length > 0 else 1.0

                # BM25 term-frequency component
                tf_score: float = (
                    tf * (K1 + 1)
                ) / (
                    tf + K1 * length_norm
                )

                # Add term contribution to chunk score
                scores[chunk_id] = scores.get(chunk_id, 0.0) + idf * tf_score

        # Rank chunks by score
        ranked_chunks = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0])
        )

        # Return top K chunks
        retrieved: list[dict] = []

        for chunk_id, score in ranked_chunks[:TOP_K]:
            chunk = chunk_lookup[chunk_id]

            retrieved.append({
                "chunk_id": chunk_id,
                "doc_id": chunk["doc_id"],
                "path": chunk["path"],
                "text": chunk["text"],
                "score": score
            })

        results.append({
            "question_id": question["id"],
            "question": question["question"],
            "retrieved_chunks": retrieved
        })

    # Export retrieval results
    output_path = Path("artifacts/retrieval_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2, ensure_ascii=False)

    return results


    


def run_pipeline() -> None:
    documents : list[dict]  = load_documents("./docs/*")

    chunks = chunk_documents(documents)

    index = build_index(chunks) # TODO: change to chunks

    questions : list = load_questions("./questions.json")

    retrieval_results = retrieve_all(
        questions,
        index,
        chunks
    )

#     answers = generate_all_answers(
#         questions,
#         retrieval_results
#     )

#     validation_results = validate_citations(
#         answers,
#         retrieval_results
#     )

#     export_results(
#         documents,
#         chunks,
#         retrieval_results,
#         answers,
#         validation_results
#     )

#     validate_artifacts()

def main():
    run_pipeline()

    
    


if __name__ == "__main__":
    main()



        

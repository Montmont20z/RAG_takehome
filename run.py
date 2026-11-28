import json
from pathlib import Path
import constants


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
                "chunk_id": f"chunk_{chunk_index}",
                "doc_id": document["doc_id"],
                "text": text,
                "start_char": start,
                "end_char": end,
            })

            # exit early so the last chunk wont overlap with second last chunk
            if end >= len(content):
                break

        out.append({"path": document["path"], "chunks": chunks})
        chunks = []

    
    output_path = Path("artifacts/chunks.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=2, ensure_ascii=False)

    return out

def load_questions(path : str) -> list:
    with open(path, "r", encoding="utf-8") as file:
        data = json.load(file)
        return data


def run_pipeline() -> None:
    documents : list[dict]  = load_documents("./docs/*")

    chunks = chunk_documents(documents)

#     index = build_index(chunks)

    questions : list = load_questions("./questions.json")

#     retrieval_results = retrieve_all(
#         questions,
#         index
#     )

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
    # questions : list = load_questions("./questions.json")

    # for question in questions:
    #     print(question["id"])
    #     print(question["question"])
    #     print(question)

    
    


if __name__ == "__main__":
    main()



        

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
                "source": str(file_path),
                "content": file_path.read_text(encoding="utf-8"),
            })
    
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
        content : str  = document["content"]
        chunks : list[str] = []

        # split into chunk
        for start in range(0, len(content), step):
            # print(document["source"])
            end : int = start + constants.CHUNK_SIZE_CHAR
            chunk : str = content[start:end]
            chunks.append(chunk)

            # exit early so the last chunk wont overlap with second last chunk
            if end >= len(content):
                break

        out.append({"source": document["source"], "chunks": chunks})
        chunks = []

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



        

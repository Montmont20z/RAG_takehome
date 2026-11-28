from enum import Enum

class Status(Enum):
    DOCUMENTS_LOADED = 1
    CHUNKS_CREATED = 2
    INDEX_BUILT = 3
    QUESTIONS_LOADED = 4
    RETRIEVAL_COMPLETE = 5
    ANSWERS_GENERATED = 6
    CITATIONS_VALIDATED = 7 # is the answer correctly citation 
    RESULTS_EXPORTED = 8
    VALIDATION_COMPLETE = 9 # is all the artifacts generated correctly
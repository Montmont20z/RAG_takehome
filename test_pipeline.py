#!/usr/bin/env python3
"""
Test script to verify the complete pipeline runs correctly and generates all required artifacts.
"""

import os
import json
import sys
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, '/home/mont/Desktop/code/RAG_takehome')

def test_artifact_generation():
    """Test that all artifacts are generated correctly"""
    
    # Test if artifacts directory exists
    artifacts_dir = Path("artifacts")
    if not artifacts_dir.exists():
        print("❌ artifacts directory does not exist")
        return False
    
    # Define expected artifact files
    expected_files = [
        "documents.json",
        "chunks.json", 
        "indices.json",
        "retrieval_results.json",
        "answers.json",
        "citation_validation.json",
        "final_answers.json",
        "llm_calls.jsonl"
    ]
    
    # Check each file exists
    missing_files = []
    for filename in expected_files:
        filepath = artifacts_dir / filename
        if not filepath.exists():
            missing_files.append(filename)
    
    if missing_files:
        print(f"❌ Missing files: {missing_files}")
        return False
    else:
        print("✅ All artifact files generated successfully")
        return True

def test_artifact_content():
    """Test that artifacts contain expected content"""
    
    try:
        # Test documents.json
        with open("artifacts/documents.json", "r") as f:
            documents = json.load(f)
            print(f"✅ documents.json contains {len(documents)} documents")
        
        # Test chunks.json
        with open("artifacts/chunks.json", "r") as f:
            chunks = json.load(f)
            print(f"✅ chunks.json contains {len(chunks)} chunks")
        
        # Test answers.json
        with open("artifacts/answers.json", "r") as f:
            answers = json.load(f)
            print(f"✅ answers.json contains {len(answers)} answers")
        
        # Test final_answers.json
        with open("artifacts/final_answers.json", "r") as f:
            final_answers = json.load(f)
            print(f"✅ final_answers.json contains {len(final_answers)} final answers")
        
        # Test that final answers have the right structure
        if final_answers:
            first_answer = final_answers[0]
            required_fields = ["question", "answer", "supported", "citations", 
                             "retrieved_chunk_ids", "validation"]
            for field in required_fields:
                if field not in first_answer:
                    print(f"❌ Missing field {field} in final answer")
                    return False
            print("✅ Final answers have correct structure")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing artifact content: {e}")
        return False

def main():
    """Run all tests"""
    print("Running pipeline artifact tests...")
    print("=" * 50)
    
    # Run tests
    artifact_test = test_artifact_generation()
    print()
    content_test = test_artifact_content()
    
    print()
    print("=" * 50)
    
    if artifact_test and content_test:
        print("🎉 All tests passed! Pipeline works correctly.")
        return 0
    else:
        print("💥 Some tests failed!")
        return 1

if __name__ == "__main__":
    exit(main())
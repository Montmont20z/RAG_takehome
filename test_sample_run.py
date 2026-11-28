#!/usr/bin/env python3
"""
Simple test to verify the pipeline runs with sample data.
"""

import os
import sys
import json
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, '/home/mont/Desktop/code/RAG_takehome')

def create_sample_data():
    """Create sample data for testing"""
    
    # Create docs directory and sample documents
    docs_dir = Path("./docs")
    docs_dir.mkdir(exist_ok=True)
    
    # Create sample markdown files
    sample_docs = [
        {
            "path": docs_dir / "python.md",
            "content": "Python is a high-level programming language. Python supports object-oriented programming. Python is widely used in data science and machine learning."
        },
        {
            "path": docs_dir / "java.md", 
            "content": "Java is a popular programming language. Java supports object-oriented programming. Java is used in enterprise applications."
        }
    ]
    
    for doc in sample_docs:
        doc["path"].write_text(doc["content"])
    
    # Create sample questions.json
    questions_data = [
        {
            "id": 1,
            "question": "Does Python support OOP?"
        },
        {
            "id": 2,
            "question": "What is Java used for?"
        }
    ]
    
    with open("questions.json", "w") as f:
        json.dump(questions_data, f, indent=2)
    
    print("Sample data created successfully")

def main():
    """Test that the pipeline runs without errors"""
    
    # First, make sure we have sample data
    if not Path("questions.json").exists():
        create_sample_data()
    
    print("Testing pipeline execution...")
    
    try:
        # Import and run the pipeline
        import run
        run.run_pipeline()
        print("✅ Pipeline executed successfully!")
        
        # Check that artifacts were created
        artifacts_dir = Path("artifacts")
        if artifacts_dir.exists():
            print(f"✅ Artifacts directory created with {len(list(artifacts_dir.iterdir()))} files")
            for file in artifacts_dir.iterdir():
                print(f"  - {file.name}")
        else:
            print("❌ Artifacts directory not found")
            return 1
            
        return 0
        
    except Exception as e:
        print(f"❌ Pipeline execution failed: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())
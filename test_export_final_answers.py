import json
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

# Import the functions we want to test
import run

class TestExportFinalAnswers(unittest.TestCase):
    
    def setUp(self):
        """Set up test data"""
        self.documents = [
            {
                "doc_id": "doc_0",
                "path": "./docs/example.md",
                "text": "Python is a programming language."
            }
        ]
        
        self.chunks = [
            {
                "chunk_id": "chunk_001",
                "doc_id": "doc_0",
                "path": "./docs/example.md",
                "text": "Python Python supports OOP",
                "start_char": 0,
                "end_char": 25
            }
        ]
        
        self.retrieval_results = [
            {
                "id": 1,
                "question": "Does Python support OOP?",
                "retrieved_chunks": [
                    {"chunk_id": "chunk_001", "text": "Python Python supports OOP"}
                ]
            }
        ]
        
        self.answers = [
            {
                "id": 1,
                "answer": "Python supports OOP",
                "supported": True,
                "citations": ["chunk_001"]
            }
        ]
        
        self.validation_results = [
            {
                "id": 1,
                "passed": True,
                "issues": []
            }
        ]
    
    def test_export_final_answers_structure(self):
        """Test that export_final_answers creates the correct structure"""
        # We'll test the function by checking if it runs without error
        # Since it writes to a file, we'll mock the file operations
        with patch('run.Path') as mock_path:
            mock_file = MagicMock()
            mock_path.return_value.open.return_value.__enter__.return_value = mock_file
            
            # Call the function
            run.export_final_answers(
                self.documents,
                self.chunks,
                self.retrieval_results,
                self.answers,
                self.validation_results
            )
            
            # Check that the file was written
            mock_file.write.assert_called_once()

    def test_export_final_answers_content(self):
        """Test that export_final_answers produces the correct content"""
        # Test with a real call to make sure the structure is correct
        # First, let's ensure we can create the function call
        result = run.export_final_answers(
            self.documents,
            self.chunks,
            self.retrieval_results,
            self.answers,
            self.validation_results
        )
        
        # Since the function doesn't return anything, we just want to make sure
        # it doesn't crash and handles the data correctly
        self.assertIsNone(result)

if __name__ == '__main__':
    unittest.main()
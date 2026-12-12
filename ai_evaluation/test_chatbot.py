import json
import pytest_
import urllib.request
from deepeval import assert_test
from deepeval.models import OllamaModel
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric
)
from deepeval.test_case import LLMTestCase

from test_data import TEST_CASES

#setting llama as evaluation judge 

judge_model = OllamaModel(
    model = "llama3.2:1b",
    base_url = "http://localhost:11434",
    temperature = 0
)

def ask_rag_chatbot(question):
        url = "http://localhost:8000/api/v1/chat"
        
        payload = {
            "question": question,
            "top_k": 3,
        }
        request = urllib.request.Request(
            url,
            method="POST",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=180) as response:
            return json.loads(response.read().decode("utf-8"))
        
        
@pytest.mark.parametrize("data", TEST_CASES)

def test_rag_chatbot(data):

            # Step 1: Send question to our RAG application
            response = ask_rag_chatbot(data["question"])

            # Step 2: Extract chatbot answer
            actual_answer = response["answer"]

            # Step 3: Extract retrieved document passages
            retrieval_context = [
                source["text"]
                for source in response.get("sources", [])
                if source.get("text")
            ]

            # Step 4: Create DeepEval test case
            test_case = LLMTestCase(
                input=data["question"],
                actual_output=actual_answer,
                expected_output=data["expected_answer"],
                retrieval_context=retrieval_context
            )

            # Step 5: Define evaluation metrics
            metrics = [
                AnswerRelevancyMetric(
                    threshold=0.6,
                    model=judge_model
                ),
                FaithfulnessMetric(
                    threshold=0.6,
                    model=judge_model
                )
            ]

            # Step 6: Execute evaluation
            assert_test(test_case, metrics)

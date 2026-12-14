
import json
import urllib.request

import pytest
from .result_logger import save_results_to_csv

from deepeval import assert_test
from deepeval.models import OllamaModel
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric
)
from deepeval.test_case import LLMTestCase

from .test_data import TEST_CASES   #only inside the exact same folder (package) as the file running the import, only works if both files are inside the same folder also contaitning __init__.py 


# Llama 3.2 1B acts as our evaluation judge
judge_model = OllamaModel(
    model="gemma3:12b",
    base_url="http://localhost:11434",
    temperature=0
)




def ask_rag_chatbot(question):
    url = "http://localhost:8000/api/v1/chat"

    payload = {
        "question": question,
        "top_k": 3
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(request, timeout=280) as response:
        return json.loads(response.read().decode("utf-8"))


@pytest.mark.parametrize("data", TEST_CASES)
def test_rag_chatbot(data):

    # Step 1: Send question to RAG application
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

    # Step 6: Execute metrics and collect results
    result = {
        "question": data["question"],
        "expected_answer": data["expected_answer"],
        "actual_answer": actual_answer,
        "retrieval_context": " | ".join(retrieval_context)
    }

    all_passed = True

    for metric in metrics:

        metric.measure(test_case)

        metric_name = metric.__class__.__name__

        result[f"{metric_name}_score"] = metric.score
        result[f"{metric_name}_reason"] = metric.reason

        if metric.score is None or metric.score < metric.threshold:
            all_passed = False

    # Step 7: Record overall status
    result["overall_status"] = "PASS" if all_passed else "FAIL"

    # Step 8: Save results before reporting test failure
    save_results_to_csv(result)

    print("\nEvaluation Results:")
    print(result)

    # Step 9: Let pytest report the final status
    assert all_passed, "One or more DeepEval metrics failed."
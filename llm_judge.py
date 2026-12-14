from deepeval.models import OllamaModel

judge_model = OllamaModel(
    temperature=0, #baseline configuration so the model evaluates properly in every scenario
    model="gemma3:12b",
    base_url="http://localhost:11434"
)

if __name__ == "__main__":
    print(f"Configured DeepEval model: {judge_model.get_model_name()}")
    response = judge_model.generate( #.generate() is a built-in method provided by the deepeval library
            "Explain what a Retrieval-Augmented Generation (RAG) system is in two sentences."

    )
    print("Evaluator model response:")
    print(response)



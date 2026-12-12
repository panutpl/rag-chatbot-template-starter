from deepeval.models import OllamaModel

judge_model = OllamaModel(
    temperature=0, #baseline configuration so the model evaluates properly in every scenario
    model="llama3.2:1b",
    base_url="http://localhost:11434"
)

if __name__ == "__main__":
    response = judge_model.generate(
            "Explain what a Retrieval-Augmented Generation (RAG) system is in two sentences."

    )
    print("Evaluator model response:")
    print(response)




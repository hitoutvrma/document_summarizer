import time

from rag.llm import get_llm
from graph.workflow import create_workflow

from evaluation.metrics import (
    calculate_rouge,
    calculate_bertscore,
    evaluate_quality
)


MODELS = [
    "qwen",
    "llama",
    "mistral"
]


def benchmark(
    retriever,
    prompt,
    reference
):

    results = []

    query = (
        "Provide a comprehensive and accurate "
        "summary of this document."
    )

    for model_name in MODELS:

        print("\n" + "=" * 50)
        print(f"Testing model: {model_name}")
        print("=" * 50)

        llm = get_llm(model_name)

        workflow = create_workflow(
            retriever,
            llm,
            prompt
        )

        start = time.perf_counter()

        result = workflow.invoke({
            "query": query,
            "documents": [],
            "context": "",
            "summary": ""
        })

        end = time.perf_counter()

        summary = result["summary"]

        latency = end - start

        print("Calculating ROUGE-L...")

        rouge = calculate_rouge(
            reference,
            summary
        )

        print("Calculating BERTScore...")

        bertscore = calculate_bertscore(
            reference,
            summary
        )

        print("Evaluating quality...")

        quality = evaluate_quality(
            reference,
            summary,
            llm
        )

        result_data = {
            "model": model_name,
            "rougeL": round(rouge, 4),
            "bertscore": round(bertscore, 4),
            "quality": quality,
            "latency": round(latency, 2),
            "summary": summary
        }

        results.append(result_data)

        print("\nResults:")
        print(result_data)

    return results
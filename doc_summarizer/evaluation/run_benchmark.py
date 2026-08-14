from rag.loader import load_pdf
from rag.splitter import split_text
from rag.embeddings import get_embedding_model
from rag.vectorstore import create_vectorstore
from rag.retriever import create_retriever
from rag.prompts import SUMMARY_PROMPT

from evaluation.benchmark import benchmark


PDF_PATH = "data/documents/research_paper.pdf"

REFERENCE_PATH = (
    "data/references/research_paper.txt"
)


def main():

    print("Loading document...")

    text = load_pdf(PDF_PATH)

    chunks = split_text(text)

    print(f"Created {len(chunks)} chunks")

    print("Loading embeddings...")

    embeddings = get_embedding_model()

    print("Creating FAISS...")

    vectorstore = create_vectorstore(
        chunks,
        embeddings
    )

    print("Creating retriever...")

    retriever = create_retriever(
        vectorstore
    )

    with open(
        REFERENCE_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        reference = file.read()

    results = benchmark(
        retriever,
        SUMMARY_PROMPT,
        reference
    )

    print("\n\n")
    print("=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    for result in results:

        print(
            f"\nModel: {result['model']}"
        )

        print(
            f"ROUGE-L: {result['rougeL']}"
        )

        print(
            f"BERTScore: {result['bertscore']}"
        )

        print(
            f"Quality: {result['quality']}"
        )

        print(
            f"Latency: {result['latency']} seconds"
        )


if __name__ == "__main__":
    main()
from rag.loader import load_pdf
from rag.splitter import split_text
from rag.embeddings import get_embedding_model
from rag.vectorstore import create_vectorstore
from rag.retriever import create_retriever
from rag.llm import get_llm
from rag.prompts import SUMMARY_PROMPT

from graph.workflow import create_workflow


PDF_PATH = "data/documents/research_paper.pdf"


def main():

    print("Loading PDF...")

    text = load_pdf(PDF_PATH)

    print(f"Extracted {len(text)} characters")

    print("Splitting document...")

    chunks = split_text(text)

    print(f"Created {len(chunks)} chunks")

    print("Loading embeddings...")

    embeddings = get_embedding_model()

    print("Creating FAISS vector store...")

    vectorstore = create_vectorstore(
        chunks,
        embeddings
    )

    print("Creating retriever...")

    retriever = create_retriever(vectorstore)

    print("Loading LLM...")

    llm = get_llm("qwen")

    print("Creating LangGraph workflow...")

    workflow = create_workflow(
        retriever,
        llm,
        SUMMARY_PROMPT
    )

    print("Generating summary...")

    result = workflow.invoke({
        "query": "Provide a comprehensive summary of this document.",
        "documents": [],
        "context": "",
        "summary": ""
    })

    print("\n" + "=" * 60)
    print("FINAL SUMMARY")
    print("=" * 60)

    print(result["summary"])


if __name__ == "__main__":
    main()
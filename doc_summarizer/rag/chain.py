from langchain_core.output_parsers import StrOutputParser


def format_documents(documents):

    return "\n\n".join(
        document.page_content
        for document in documents
    )


def create_rag_chain(retriever, llm, prompt):

    def rag_pipeline(query):

        documents = retriever.invoke(query)

        context = format_documents(documents)

        messages = prompt.invoke({
            "context": context
        })

        response = llm.invoke(messages)

        return response.content

    return rag_pipeline
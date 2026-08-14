def create_retriever(vectorstore):

    return vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 15,
            "fetch_k": 40
        }
    )
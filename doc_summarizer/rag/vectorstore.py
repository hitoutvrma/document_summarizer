from langchain_community.vectorstores import FAISS


def create_vectorstore(chunks, embeddings):

    vectorstore = FAISS.from_texts(
        texts=chunks,
        embedding=embeddings
    )

    return vectorstore
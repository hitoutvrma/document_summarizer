from typing import TypedDict

from langgraph.graph import StateGraph, START, END


class GraphState(TypedDict):
    query: str
    documents: list
    context: str
    summary: str


def create_workflow(retriever, llm, prompt):

    def retrieve_node(state: GraphState):

        documents = retriever.invoke(
            state["query"]
        )

        context = "\n\n".join(
            document.page_content
            for document in documents
        )

        return {
            "documents": documents,
            "context": context
        }

    def summarize_node(state: GraphState):

        messages = prompt.invoke({
            "context": state["context"]
        })

        response = llm.invoke(messages)

        return {
            "summary": response.content
        }

    graph = StateGraph(GraphState)

    graph.add_node(
        "retrieve",
        retrieve_node
    )

    graph.add_node(
        "summarize",
        summarize_node
    )

    graph.add_edge(
        START,
        "retrieve"
    )

    graph.add_edge(
        "retrieve",
        "summarize"
    )

    graph.add_edge(
        "summarize",
        END
    )

    return graph.compile()
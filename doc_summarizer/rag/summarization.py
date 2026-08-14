from langchain_core.prompts import ChatPromptTemplate


MAP_PROMPT = ChatPromptTemplate.from_template(
    """
You are summarizing one section of a larger document.

Summarize the following section accurately.

Preserve:
- important facts
- key arguments
- important findings
- important technical details

Do not add information that is not present.

Section:

{context}

Section summary:
"""
)

REDUCE_PROMPT = ChatPromptTemplate.from_template(
    """
You are an expert document summarization assistant.

Below are summaries of different sections of the same document.

Combine them into one coherent final summary.

The final summary should:
- cover the major ideas of the document
- avoid unnecessary repetition
- preserve important findings
- maintain factual accuracy
- have a logical structure

Do not introduce information that is not contained in the section summaries.

Section summaries:

{summaries}

Final summary:
"""
)

def reduce_summaries(summaries, llm):

    current = summaries

    while len(current) > 1:

        batches = list(
            batch_items(current, 5)
        )

        next_level = []

        for batch in batches:

            combined = "\n\n".join(batch)

            messages = REDUCE_PROMPT.invoke({
                "summaries": combined
            })

            response = llm.invoke(messages)

            next_level.append(
                response.content
            )

        current = next_level

    return current[0]

def map_reduce_summary(chunks, llm):

    summaries = []

    for i, chunk in enumerate(chunks):

        print(
            f"Map {i + 1}/{len(chunks)}"
        )

        messages = MAP_PROMPT.invoke({
            "context": chunk.page_content
        })

        response = llm.invoke(messages)

        summaries.append(
            response.content
        )

    return reduce_summaries(
        summaries,
        llm
    )

def batch_items(items, batch_size=5):

    for i in range(0, len(items), batch_size):

        yield items[i:i + batch_size]
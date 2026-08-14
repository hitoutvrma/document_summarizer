from langchain_core.prompts import ChatPromptTemplate


SUMMARY_PROMPT = ChatPromptTemplate.from_template(
    """
You are an expert document summarization assistant.

Your task is to summarize the provided document context accurately.

Use ONLY the information provided in the context.

Do not add facts that are not present in the context.

Create a clear and meaningful summary containing:

1. Main objective
2. Important concepts
3. Methodology or approach
4. Key findings
5. Conclusion

If the provided context does not contain enough information,
clearly state that instead of making up information.

Context:
{context}

Generate the summary:
"""
)

JUDGE_PROMPT = """
Evaluate the generated summary against the reference summary.

Give scores from 1 to 10 for:

1. Factual accuracy
2. Relevance
3. Completeness
4. Coherence
5. Hallucination avoidance

Return the scores and a short justification.

Reference:
{reference}

Generated summary:
{summary}
"""
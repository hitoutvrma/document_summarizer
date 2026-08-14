from langchain_core.prompts import ChatPromptTemplate


JUDGE_PROMPT = ChatPromptTemplate.from_template(
    """
Evaluate the generated summary against the reference summary.

Give an overall quality score from 1 to 10.

Consider:
- factual accuracy
- relevance
- completeness
- clarity

Reference summary:
{reference}

Generated summary:
{summary}

Return your answer in this format:

Score: X/10
Reason: one short sentence
"""
)
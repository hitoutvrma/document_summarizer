from rouge_score import rouge_scorer
from bert_score import score

from evaluation.prompts import JUDGE_PROMPT


def calculate_rouge(reference, candidate):

    scorer = rouge_scorer.RougeScorer(
        ["rougeL"],
        use_stemmer=True
    )

    scores = scorer.score(
        reference,
        candidate
    )

    return scores["rougeL"].fmeasure


def calculate_bertscore(reference, candidate):

    precision, recall, f1 = score(
        [candidate],
        [reference],
        lang="en"
    )

    return f1.item()


def evaluate_quality(reference, candidate, llm):

    messages = JUDGE_PROMPT.invoke({
        "reference": reference,
        "summary": candidate
    })

    response = llm.invoke(messages)

    return response.content
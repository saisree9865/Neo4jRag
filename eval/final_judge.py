"""Final judge: one verdict per answer (correct / partially correct / incorrect) without a reference answer.

The judge sees the question, the answer, the retrieved context and every metric score with its reason, and
decides from the context itself; the metric scores are hints. The verdict is stored as the "Accuracy" metric:
score 1 for correct, 0 otherwise, so the average over questions is the share of answers judged correct.
"""
import json
from typing import Literal

from pydantic import BaseModel, field_validator


class Verdict(BaseModel):
    verdict: Literal["correct", "partially correct", "incorrect"]
    confidence: Literal["high", "medium", "low"]
    answered: bool
    reason: str

    @field_validator("verdict", "confidence", mode="before")
    @classmethod
    def _normalise(cls, v):  # e.g. "Partially_correct" -> "partially correct"
        return " ".join(str(v).replace("_", " ").split()).lower()


PROMPT = """You are grading one answer from a retrieval-augmented question-answering system.
There is no reference answer: decide from the retrieved context alone.

Verdicts:
- correct: the answer addresses the whole question and every fact in it (names, IDs, numbers, dates, totals,
  statuses) is supported by the context. If the context does not contain the answer and the answer clearly says
  so without guessing, that is also correct.
- partially correct: on the right track, but it misses part of the question or adds minor details the context
  does not support.
- incorrect: it contradicts the context, invents facts, gets a key name, ID or number wrong, does not answer the
  question, or says the information is not available when the context does contain it.

How to work:
1. Read the question and the context and work out what the context says the answer should be. For totals,
   counts or averages, recompute them from the context.
2. Compare the answer with that.
3. Only then look at the automatic metric scores. They come from other LLM judges and can be wrong; use them as
   hints, never as the verdict.

Confidence: high if the context clearly settles it, medium if some judgement was needed, low if the context is
ambiguous or incomplete.

Question:
{question}

Answer:
{answer}

Retrieved context ({n} items):
{context}

Automatic metric scores (0 to 1, higher is better unless marked lower is better):
{scores}

Return JSON with "verdict", "confidence", "answered" (false if the answer only says the information is not
available instead of answering, true otherwise) and "reason" (one or two sentences naming the fact that decided
it)."""


def _scores_text(scores: list[dict], lower_is_better: set) -> str:
    lines = []
    for s in scores:
        if s.get("score") is None:
            continue
        note = " (lower is better)" if s["metric"] in lower_is_better else ""
        reason = " ".join((s.get("reason") or "").split())[:300]
        lines.append(f"- {s['component']} / {s['metric']}{note}: {s['score']:.2f}. {reason}")
    return "\n".join(lines) or "(none)"


def _parse(out) -> Verdict:
    out = out[0] if isinstance(out, tuple) else out  # DeepEval models return (output, cost)
    if isinstance(out, BaseModel):
        return Verdict.model_validate(out.model_dump())
    return Verdict.model_validate(json.loads(str(out)))


async def judge_answer(model, component: str, question: str, answer: str, pieces: list[str],
                       scores: list[dict], lower_is_better: set) -> dict:
    """Score entry for the Accuracy metric of one answer."""
    context = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(pieces, 1)) or "(nothing was retrieved)"
    prompt = PROMPT.format(question=question, answer=answer or "(empty)", n=len(pieces), context=context,
                           scores=_scores_text(scores, lower_is_better))
    entry = {"component": component, "metric": "Accuracy"}
    for attempt in range(2):  # one retry: a malformed or timed-out judge reply should not drop the question
        try:
            v = _parse(await model.a_generate(prompt, schema=Verdict))
            break
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
    else:
        return {**entry, "score": None, "reason": None, "error": error}
    declined = "" if v.answered else " The answer declined (said the information is not available)."
    return {**entry, "score": 1.0 if v.verdict == "correct" else 0.0, "verdict": v.verdict,
            "confidence": v.confidence, "answered": v.answered,
            "reason": f"{v.verdict.capitalize()} ({v.confidence} confidence).{declined} {v.reason}", "error": None}

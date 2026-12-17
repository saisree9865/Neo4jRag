"""RAGAS scoring for the rows produced by eval.run_eval.

Needs: pip install ragas langchain-openai
The judge model is RAGAS_JUDGE_DEPLOYMENT (default: the chat deployment). If your chat deployment is a
reasoning model and RAGAS errors on unsupported parameters, set RAGAS_JUDGE_DEPLOYMENT to a non-reasoning one.
"""
import math
import os

from azure.identity import DefaultAzureCredential, get_bearer_token_provider

from graphrag.clients import CHAT_MODEL, EMBED_MODEL

JUDGE_MODEL = os.getenv("RAGAS_JUDGE_DEPLOYMENT", CHAT_MODEL)
MODE_NAMES = {"vector_only": "Azure AI Search only", "graphrag": "Azure AI Search + Neo4j"}
LABELS = [
    ("faithfulness", "Faithfulness (RAGAS)"),
    ("context_recall", "Context recall (RAGAS)"),
    ("context_precision", "Context precision (RAGAS)"),
    ("factual_correctness", "Factual correctness (RAGAS)"),
    ("relevan", "Response relevancy (RAGAS)"),
]


def _label(col: str) -> str:
    return next((text for key, text in LABELS if key in col), col)


def _azure_kwargs() -> dict:
    kw = {
        "azure_endpoint": os.environ["AZURE_OPENAI_ENDPOINT"],
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    }
    key = os.getenv("AZURE_OPENAI_API_KEY")
    if key:
        kw["api_key"] = key
    else:
        kw["azure_ad_token_provider"] = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
        )
    return kw


def _mean(rows: list[dict], col: str) -> float:
    vals = [r["ragas"][col] for r in rows if r.get("ragas") and r["ragas"].get(col) is not None]
    return sum(vals) / len(vals) if vals else float("nan")


def _fmt(v: float) -> str:
    return "n/a" if math.isnan(v) else f"{v:.3f}"


def score(rows: list[dict]) -> str:
    """Add r['ragas'] = {metric: value} to every row and return a printable comparison table."""
    from langchain_openai import AzureChatOpenAI, AzureOpenAIEmbeddings
    from ragas import EvaluationDataset, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        FactualCorrectness,
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )
    from ragas.run_config import RunConfig

    class JudgeChat(AzureChatOpenAI):
        """RAGAS forces temperature=0.01; reasoning models reject it, so drop it from the request."""

        def _get_request_payload(self, *args, **kwargs):
            payload = super()._get_request_payload(*args, **kwargs)
            payload.pop("temperature", None)
            return payload

    kw = _azure_kwargs()
    llm = LangchainLLMWrapper(JudgeChat(azure_deployment=JUDGE_MODEL, **kw))
    embeddings = LangchainEmbeddingsWrapper(AzureOpenAIEmbeddings(azure_deployment=EMBED_MODEL, **kw))
    metrics = [Faithfulness(), LLMContextRecall(), LLMContextPrecisionWithReference(),
               FactualCorrectness(), ResponseRelevancy()]

    for mode in MODE_NAMES:
        mrows = [r for r in rows if r["mode"] == mode]
        if not mrows:
            continue
        data = EvaluationDataset.from_list([
            {"user_input": r["question"], "retrieved_contexts": r["contexts"],
             "response": r["answer"], "reference": r["reference"]}
            for r in mrows
        ])
        print(f"RAGAS: scoring {len(mrows)} answers for '{MODE_NAMES[mode]}' (judge: {JUDGE_MODEL})...")
        df = evaluate(data, metrics=metrics, llm=llm, embeddings=embeddings,
                      run_config=RunConfig(max_workers=4, timeout=240)).to_pandas()
        cols = [c for c in df.columns if df[c].dtype.kind in "fi"]
        for i, r in enumerate(mrows):
            r["ragas"] = {c: (None if math.isnan(float(df.iloc[i][c])) else float(df.iloc[i][c])) for c in cols}

    vec = [r for r in rows if r["mode"] == "vector_only"]
    gr = [r for r in rows if r["mode"] == "graphrag"]
    cols = list(dict.fromkeys(c for r in rows for c in (r.get("ragas") or {})))
    if not cols:
        return "RAGAS produced no scores (every metric call failed; check the errors above)."

    A, B, w = MODE_NAMES["vector_only"], MODE_NAMES["graphrag"], 40
    lines = ["\n===== RAGAS =====", f"\n{'':<{w}} | {A:<22} | {B:<22}", f"{'-' * w}-|-{'-' * 22}-|-{'-' * 22}"]
    for c in cols:
        lines.append(f"{_label(c):<{w}} | {_fmt(_mean(vec, c)):<22} | {_fmt(_mean(gr, c)):<22}")

    fc = next((c for c in cols if "factual_correctness" in c), None)
    if fc:
        lines += ["", "## By question type (RAGAS factual correctness)", "",
                  f"{'Type':<14} | {'Questions':<9} | {A:<22} | {B:<22}",
                  f"{'-' * 14}-|-{'-' * 9}-|-{'-' * 22}-|-{'-' * 22}"]
        for t in dict.fromkeys(r["type"] for r in rows):
            v = [r for r in vec if r["type"] == t]
            g = [r for r in gr if r["type"] == t]
            lines.append(f"{t:<14} | {len(v):<9} | {_fmt(_mean(v, fc)):<22} | {_fmt(_mean(g, fc)):<22}")
    return "\n".join(lines)

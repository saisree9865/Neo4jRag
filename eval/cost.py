"""Token usage and cost of answering one question, for each setup (Neo4j only, Azure AI Search only, Combined).

Runs only the answer pipeline (no judge): embed the question, retrieve, generate the answer. Token counts are the
`usage` Azure OpenAI returns for each call. Cost = tokens x price per 1M tokens (USD). Defaults are Microsoft's list
prices (PRICE_SOURCE); override any of them in .env:

  PRICE_EMBEDDING_PER_1M     text-embedding-3-small
  PRICE_CHAT_INPUT_PER_1M    chat model input tokens
  PRICE_CHAT_OUTPUT_PER_1M   chat model output tokens (reasoning tokens are billed as output)

Azure AI Search and Neo4j hosting are billed per hour/tier, not per token, so they are not included.
Saves eval/results/deepeval_<timestamp>_cost.json; python -m eval.compare picks up the latest one.

Usage: python -m eval.cost [--mode <setups, comma separated>] [--limit N] [--k 5]
"""
import argparse
import logging
import json
import os
import sys
from datetime import datetime

from graphrag.clients import CHAT_MODEL, EMBED_MODEL, openai_client
from graphrag.query import generate

from .deepeval_eval import HERE, MODE_GROUPS, MODES, context_builder, retriever


class Meter:
    """Records the token usage of every chat and embedding call made through one AzureOpenAI client."""

    def __init__(self, client):
        self.calls = []
        chat, emb = client.chat.completions, client.embeddings
        chat_create, emb_create = chat.create, emb.create

        def metered_chat(*a, **kw):
            r = chat_create(*a, **kw)
            u = r.usage
            self.calls.append({"kind": "chat", "input": u.prompt_tokens, "output": u.completion_tokens,
                               "reasoning": getattr(u.completion_tokens_details, "reasoning_tokens", None) or 0})
            return r

        def metered_embed(*a, **kw):
            r = emb_create(*a, **kw)
            self.calls.append({"kind": "embedding", "input": r.usage.prompt_tokens})
            return r

        chat.create, emb.create = metered_chat, metered_embed

    def since(self, n: int) -> dict:
        new = self.calls[n:]
        chat = [c for c in new if c["kind"] == "chat"]
        return {"embedding": sum(c["input"] for c in new if c["kind"] == "embedding"),
                "chat_input": sum(c["input"] for c in chat), "chat_output": sum(c["output"] for c in chat),
                "reasoning": sum(c["reasoning"] for c in chat)}


# Azure OpenAI list prices, USD per 1M tokens, from Microsoft's Azure Retail Prices API (prices.azure.com, the data
# behind azure.microsoft.com/pricing). GPT-5.6-sol meters "5.6 sol ShortCo Inp/Opt Std Gl": same price in all 31
# regions. Data Zone deployments cost more (input 4.40-5.50, output 22-27.50 depending on region); cached input is
# 0.40 but is not applied here, so the chat cost is an upper bound.
PRICES = {"embedding": 0.02, "chat_input": 4.00, "chat_output": 20.00}
PRICE_SOURCE = ("Azure list prices (prices.azure.com, effective 2026-12-01, retrieved 2026-12-18): gpt-5.6-sol Global "
                "Standard short context, text-embedding-3-small Global")


def prices() -> dict:
    """PRICES, with any PRICE_* value from .env taking precedence."""
    names = {"embedding": "PRICE_EMBEDDING_PER_1M", "chat_input": "PRICE_CHAT_INPUT_PER_1M",
             "chat_output": "PRICE_CHAT_OUTPUT_PER_1M"}
    out = {k: float(os.environ[env]) if os.getenv(env) else PRICES[k] for k, env in names.items()}
    overridden = [env for env in names.values() if os.getenv(env)]
    out["source"] = PRICE_SOURCE + (f"; overridden in .env: {', '.join(overridden)}" if overridden else "")
    return out


def cost_usd(tokens: dict, p: dict) -> float | None:
    """USD for one question's tokens; None if a chat price is not set."""
    if p["chat_input"] is None or p["chat_output"] is None:
        return None
    return (tokens["embedding"] * p["embedding"] + tokens["chat_input"] * p["chat_input"]
            + tokens["chat_output"] * p["chat_output"]) / 1e6


def measure(dataset: list[dict], k: int, modes: list[str]) -> dict:
    oai = openai_client()
    meter = Meter(oai)
    out = {}
    for mode in modes:
        label = MODES[mode]
        fetch, build_context, rows = retriever(mode), context_builder(mode), []
        print(f"{label}...")
        for q in dataset:
            n = len(meter.calls)
            try:  # the production path: one retrieve, one answer
                r = fetch(oai, q["question"], k=k, use_graph=mode != "search")
                generate(oai, q["question"], build_context(r))
                rows.append({"id": q["id"], "type": q["type"], **meter.since(n)})
            except Exception as e:
                print(f"  {q['id']} FAILED: {e}")
        out[mode] = rows
        print(f"  {len(rows)} questions measured")
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    logging.getLogger("neo4j.notifications").setLevel(logging.ERROR)  # deprecation notices for queryNodes
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--k", type=int, default=5, help="top-k chunks from the chunk search")
    ap.add_argument("--mode", default="all",
                    help="setups or groups to measure, comma separated (default all), e.g. onto_neo4j,onto_hybrid")
    args = ap.parse_args()
    modes = [m for part in args.mode.split(",") for m in MODE_GROUPS.get(part.strip(), [part.strip()])]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        sys.exit(f"Unknown setup: {', '.join(unknown)}. Choose from: {', '.join([*MODES, *MODE_GROUPS])}")
    dataset = json.loads((HERE / "dataset.json").read_text(encoding="utf-8"))
    if args.limit:
        dataset = dataset[: args.limit]

    out = HERE / "results" / f"deepeval_{datetime.now():%Y%m%d_%H%M%S}_cost.json"
    out.write_text(json.dumps({"chat_model": CHAT_MODEL, "embedding_model": EMBED_MODEL, "k": args.k,
                               "setups": measure(dataset, args.k, modes)}, indent=2), encoding="utf-8")
    print(f"Token usage: {out}")
    from .compare import build_comparison, latest_runs
    if latest_runs():
        print("Comparison: " + ", ".join(map(str, build_comparison(latest_runs()))))


if __name__ == "__main__":
    main()

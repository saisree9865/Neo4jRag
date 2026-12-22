"""DeepEval judge model: Azure OpenAI or Claude on Azure, configured from .env (no keys in code).

DEEPEVAL_JUDGE_DEPLOYMENT  Azure deployment used as judge (default: AZURE_OPENAI_CHAT_DEPLOYMENT).
                           A name starting with "claude" (e.g. claude-sonnet-5-5) is called through the Anthropic
                           Messages API on the same Azure resource (<AZURE_OPENAI_ENDPOINT>/anthropic, same key).
DEEPEVAL_JUDGE_MODEL       underlying model name, e.g. gpt-4o, so DeepEval knows its features (default: deployment)
"""
import os

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"  # keep results local; must be set before deepeval is imported

from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from deepeval.models import AzureOpenAIModel

from graphrag.clients import CHAT_MODEL  # also loads .env

JUDGE_DEPLOYMENT = os.getenv("DEEPEVAL_JUDGE_DEPLOYMENT", CHAT_MODEL)


def judge_model():
    if JUDGE_DEPLOYMENT.startswith("claude"):  # Claude in Azure Foundry only speaks the Anthropic Messages API
        from deepeval.models import AnthropicModel
        return AnthropicModel(model=JUDGE_DEPLOYMENT, api_key=os.environ["AZURE_OPENAI_API_KEY"],
                              base_url=os.environ["AZURE_OPENAI_ENDPOINT"].rstrip("/") + "/anthropic")

    kwargs = {
        "model": os.getenv("DEEPEVAL_JUDGE_MODEL", JUDGE_DEPLOYMENT),
        "deployment_name": JUDGE_DEPLOYMENT,
        "base_url": os.environ["AZURE_OPENAI_ENDPOINT"],
        "api_version": os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21"),
    }
    key = os.getenv("AZURE_OPENAI_API_KEY")
    if key:
        kwargs["api_key"] = key
    else:
        kwargs["azure_ad_token_provider"] = get_bearer_token_provider(
            DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default"
        )
    return AzureOpenAIModel(**kwargs)

import os
from typing import Literal, overload

from langchain_openai import AzureChatOpenAI

AZURE_API_KEY = os.environ["AZURE_API_KEY"]
AZURE_API_BASE = os.environ["AZURE_API_BASE"]
AZURE_API_VERSION = os.environ["AZURE_API_VERSION"]

if not AZURE_API_KEY or not AZURE_API_BASE or not AZURE_API_VERSION:
    raise ValueError(
        "Azure API key, base URL, and version must be set in environment variables."
    )


@overload
def get_base_model(
    format: Literal["langchain"] = "langchain",
) -> AzureChatOpenAI: ...


@overload
def get_base_model(format: Literal["litellm"]) -> str: ...


@overload
def get_base_model(
    format: Literal["langchain", "litellm"],
) -> AzureChatOpenAI | str: ...


def get_base_model(
    format: Literal["langchain", "litellm"] = "langchain",
) -> AzureChatOpenAI | str:
    """Return the base model for the application."""
    match format:
        case "langchain":
            return AzureChatOpenAI(
                azure_deployment="gpt-5_codeassist",
                azure_endpoint=AZURE_API_BASE,
                api_key=AZURE_API_KEY,  # type: ignore
                api_version=AZURE_API_VERSION,
                model="gpt-5",
                use_responses_api=False,
                max_retries=6,
                timeout=120,
            )

        case "litellm":
            # For litellm, we return a string representation of the model
            return "azure:/gpt-5_codeassist"

        case _:
            raise ValueError(
                f"Unhandled format '{format}'. Must be 'langchain' or 'litellm'."
            )

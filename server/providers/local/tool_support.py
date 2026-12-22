"""Which local model families support native function calling."""

from __future__ import annotations

from typing import Set

# Models verified to support native function calling
# These model families have tool calling support in their OpenAI-compatible APIs
TOOL_CAPABLE_MODEL_FAMILIES: Set[str] = {
    # OpenAI's open-weight model
    "gpt-oss",
    # Meta Llama 3.x family
    "llama3.1",
    "llama3.2",
    "llama3.3",
    # Qwen 2.5 family
    "qwen2.5",
    "qwen2.5-coder",
    # Mistral family
    "mistral",
    "mistral-nemo",
    "mixtral",
    # Cohere Command R
    "command-r",
    "command-r-plus",
    # NVIDIA
    "nemotron",
    # IBM Granite 3
    "granite3-dense",
    "granite3-moe",
}


def normalize_model_name(model_name: str) -> str:
    """Normalize a model name by extracting the base family name.

    Examples:
        'llama3.1:8b' -> 'llama3.1'
        'qwen2.5:7b-instruct' -> 'qwen2.5'
        'mistral:latest' -> 'mistral'

    Args:
        model_name: The full model name with optional tag

    Returns:
        The normalized base model name
    """
    # Remove tag suffix (after colon)
    base_name = model_name.split(":")[0].strip().lower()
    return base_name


def supports_tools(model_name: str) -> bool:
    """Check if a model supports native function calling.

    Args:
        model_name: The model name to check (can include tags like ':8b')

    Returns:
        True if the model family supports tool calling
    """
    base_name = normalize_model_name(model_name)

    # Check for exact match first
    if base_name in TOOL_CAPABLE_MODEL_FAMILIES:
        return True

    # Check if any tool-capable family is a prefix of the model name
    for family in TOOL_CAPABLE_MODEL_FAMILIES:
        if base_name.startswith(family):
            return True

    return False

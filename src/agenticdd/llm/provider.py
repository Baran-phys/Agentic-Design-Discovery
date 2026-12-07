"""Lazy provider factory for the clients in vendored/ (see vendored/LICENSE)."""
from agenticdd.llm.vendored.llm.base import ChatResponse, LLMClient, Message, ToolCall

PROVIDERS = frozenset({"anthropic", "openai", "openai-compatible", "ollama"})


def add_run_arguments(parser):
    parser.add_argument("--base-url")
    parser.add_argument("--context-window", type=int, metavar="TOKENS",
                        help="Serving context size for planning the provider prompt")
    parser.add_argument("--completion-reserve", type=int, default=0, metavar="TOKENS",
                        help="Tokens to leave for the response inside the serving context")


def is_configured_client(provider, client):
    """Check the exact shipped adapter type; this is not provider attestation."""
    if provider == "anthropic":
        from agenticdd.llm.vendored.llm.anthropic_client import AnthropicClient
        return type(client) is AnthropicClient
    if provider in ("openai", "openai-compatible"):
        from agenticdd.llm.vendored.llm.openai_client import OpenAIClient
        return type(client) is OpenAIClient
    if provider == "ollama":
        from agenticdd.llm.vendored.llm.ollama_client import OllamaClient
        return type(client) is OllamaClient
    return False


def write_research_note(client, provider_name, messages, system, max_output_tokens):
    """Request a single tool-free note through the session's configured adapter."""
    if type(max_output_tokens) is not int or max_output_tokens <= 0:
        raise ValueError("The note output limit must be a positive integer")
    if not is_configured_client(provider_name, client):
        raise ValueError("A research note requires the configured provider adapter")
    if provider_name == "anthropic":
        return client.chat(messages, [], system, max_tokens=max_output_tokens)
    limit_field = "max_completion_tokens" if provider_name == "openai" else "max_tokens"
    return client.chat_note(messages, system, max_output_tokens, limit_field)


def get_client(provider, model, *, base_url=None, api_key=None, timeout=None, extra_body=None):
    """Construct the real SDK client; credentials remain inside the process."""
    if not isinstance(model, str) or not model.strip():
        raise ValueError("a model identifier is required")
    if provider == "anthropic":
        from agenticdd.llm.vendored.llm.anthropic_client import AnthropicClient
        return AnthropicClient(model=model, api_key=api_key, timeout=timeout)
    if provider in ("openai", "openai-compatible"):
        if provider == "openai-compatible" and not base_url:
            raise ValueError("openai-compatible requires a base_url")
        from agenticdd.llm.vendored.llm.openai_client import OpenAIClient
        return OpenAIClient(model=model, base_url=base_url, api_key=api_key,
                            timeout=timeout, extra_body=extra_body, host_system_notices=provider == "openai-compatible")
    if provider == "ollama":
        from agenticdd.llm.vendored.llm.ollama_client import OllamaClient
        return OllamaClient(model=model, base_url=base_url, timeout=timeout)
    raise ValueError("unknown provider: %s" % provider)

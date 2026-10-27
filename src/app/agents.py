import time

from pydantic_ai import Agent, DeferredToolRequests, ExternalToolset, ToolDefinition, capture_run_messages
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.google import GoogleProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from src.app.config import Config, ModelSpec
from src.app.prompts import SYSTEM_PROMPT


def build_model(spec: ModelSpec, cfg: Config) -> Model:
    if spec.provider == "vllm":
        return OpenAIChatModel(spec.model, provider=OpenAIProvider(base_url=cfg.vllm_base_url, api_key="EMPTY"))
    if spec.provider == "openai":
        key = cfg.openai_api_key.get_secret_value() if cfg.openai_api_key else None
        return OpenAIChatModel(spec.model, provider=OpenAIProvider(api_key=key))
    if spec.provider == "anthropic":
        key = cfg.anthropic_api_key.get_secret_value() if cfg.anthropic_api_key else None
        return AnthropicModel(spec.model, provider=AnthropicProvider(api_key=key))
    key = cfg.google_api_key.get_secret_value() if cfg.google_api_key else None
    return GoogleModel(spec.model, provider=GoogleProvider(api_key=key))


def build_agent(spec: ModelSpec, cfg: Config) -> Agent:
    settings = ModelSettings(max_tokens=cfg.max_tokens)
    if spec.temperature is not None:
        settings["temperature"] = spec.temperature
    if spec.provider == "openai" and cfg.openai_reasoning_effort:
        settings["openai_reasoning_effort"] = cfg.openai_reasoning_effort
    if spec.provider == "anthropic":
        settings["anthropic_thinking"] = {"type": "disabled"}
    return Agent(
        build_model(spec, cfg),
        name=spec.name,
        instructions=SYSTEM_PROMPT,
        output_type=[str, DeferredToolRequests],
        model_settings=settings,
        retries=0,
    )


def build_toolset(tools: list[dict]) -> ExternalToolset:
    """narzedzia w formacie OpenAI"""
    return ExternalToolset([
        ToolDefinition(
            name=t["function"]["name"],
            description=t["function"].get("description", ""),
            parameters_json_schema=t["function"]["parameters"],
            strict=False, 
        )
        for t in tools
    ])


def _first_response(messages) -> ModelResponse | None:
    return next((m for m in messages if isinstance(m, ModelResponse)), None)


def _raw_args(part: ToolCallPart) -> str:
    if isinstance(part.args, dict) and set(part.args) == {"INVALID_JSON"}:
        return part.args["INVALID_JSON"]
    return part.args_as_json_str()


async def predict(agent: Agent, query: str, tools: list[dict]) -> dict:
    """tekst + tool_calls w formacie OpenAI"""
    with capture_run_messages() as messages:
        t0 = time.perf_counter()
        try:
            await agent.run(query, toolsets=[build_toolset(tools)])
        except UnexpectedModelBehavior:
            pass  
        latency = time.perf_counter() - t0

    response = _first_response(messages)
    if response is None:
        raise RuntimeError(f"{agent.name}: brak odpowiedzi modelu")
    text = "".join(p.content for p in response.parts if isinstance(p, TextPart))
    tool_calls = [
        {"id": p.tool_call_id, "type": "function",
         "function": {"name": p.tool_name, "arguments": _raw_args(p)}}
        for p in response.parts if isinstance(p, ToolCallPart)
    ]
    return {
        "raw_output": text,
        "tool_calls": tool_calls,
        "finish_reason": response.finish_reason,
        "model_name": response.model_name,
        "latency_s": latency,
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "usage_details": response.usage.details,  
    }

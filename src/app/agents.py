import asyncio

from pydantic_ai import (
    Agent,
    DeferredToolRequests,
    ExternalToolset,
    ToolDefinition,
    capture_run_messages,
)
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
from src.app.prompts import RETRY_NOTE, SYSTEM_PROMPT
from src.app.tools import execute_call, validate_call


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
    # narzedzia w formacie OpenAI, bez zmian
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
    """pierwsza odpowiedz modelu: tekst + tool_calls jak w OpenAI"""
    with capture_run_messages() as messages:
        try:
            await agent.run(query, toolsets=[build_toolset(tools)])
        except UnexpectedModelBehavior:
            pass  # zly JSON itp., i tak oceniamy pierwsza odpowiedz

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
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
        "usage_details": response.usage.details,
    }


def check_response(response: dict, schemas: dict[str, dict]) -> list[dict]:
    """walidacja kazdego wywolania z odpowiedzi modelu"""
    calls = []
    for call in response["tool_calls"]:
        name = call["function"]["name"]
        args, errors = validate_call(name, call["function"]["arguments"], schemas)
        calls.append({"name": name, "raw_arguments": call["function"]["arguments"], "arguments": args, "errors": errors})
    if not calls and "<tool_call>" in response["raw_output"]:
        # wywolanie w tekscie, ktorego parser vLLM nie rozpoznal
        calls.append({"name": None, "raw_arguments": response["raw_output"], "arguments": None,
                      "errors": ["tool call in the text could not be parsed"]})
    return calls


async def run_agent(agent: Agent, query: str, catalog: list[dict]) -> dict:
    """system agentowy: wywolanie modelu, walidacja, jedno ponowienie, wykonanie narzedzi"""
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in catalog}
    attempts = []
    prompt = query
    for _ in range(2):  # pierwsza proba + jedno ponowienie
        response = await predict(agent, prompt, catalog)
        calls = check_response(response, schemas)
        attempts.append({
            "prompt": prompt,
            "text": response["raw_output"],
            "calls": calls,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
        })
        errors = [f"- {c['name']}: {'; '.join(c['errors'])}" for c in calls if c["errors"]]
        if not errors:
            break
        prompt = query + RETRY_NOTE.format(errors="\n".join(errors))

    last = attempts[-1]
    if not last["calls"]:
        status = "no_call"
    elif any(c["errors"] for c in last["calls"]):
        status = "invalid"
    else:
        status = "executed"
        for call in last["calls"]:
            # wywolania HTTP sa blokujace, wiec w osobnym watku
            call.update(await asyncio.to_thread(execute_call, call["name"], call["arguments"], schemas))
    return {"query": query, "status": status, "attempts": attempts}

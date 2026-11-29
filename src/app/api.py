import asyncio
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from .agents import build_agent, predict, run_agent
from .config import Config
from .tools import load_catalog

cfg = Config()
agents = {}
catalog = load_catalog()


@asynccontextmanager
async def lifespan(app: FastAPI):
    for spec in cfg.models():
        agents[spec.name] = build_agent(spec, cfg)
    agents["agent"] = build_agent(cfg.agent_spec(), cfg)
    yield
    agents.clear()


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str
    tools: list[dict]
    models: list[str] | None = None


class AgentRequest(BaseModel):
    query: str


async def _safe_predict(name: str, query: str, tools: list[dict]) -> dict:
    try:
        return await predict(agents[name], query, tools)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


@app.post("/chat")
async def chat(req: ChatRequest) -> dict[str, dict]:
    names = req.models or [name for name in agents if name != "agent"]
    results = await asyncio.gather(*(_safe_predict(n, req.query, req.tools) for n in names))
    return dict(zip(names, results))


@app.post("/agent")
async def agent(req: AgentRequest) -> dict:
    try:
        trace = await run_agent(agents["agent"], req.query, catalog)
    except Exception as e: 
        raise HTTPException(status_code=502, detail=f"model error:  {e}")
    return {"model": cfg.agent_model, **trace}


@app.get("/tools")
async def tools() -> list[dict]:
    return catalog


@app.get("/health")
async def health() -> dict:
    # czy serwer vLLM odpowiada i czy udostepnia model agenta
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            response = await client.get(f"{cfg.vllm_base_url}/models")
        served = [m["id"] for m in response.json()["data"]]
    except Exception as e:  # noqa: BLE001
        return {"model": cfg.agent_model, "vllm": False, "detail": f"{type(e).__name__}: {e}"}
    return {"model": cfg.agent_model, "vllm": cfg.agent_model in served, "served": served}

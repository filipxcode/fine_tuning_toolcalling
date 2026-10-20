import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from .agents import build_agent, predict
from .config import ApiConfig

agents = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = ApiConfig()
    for spec in cfg.models():
        agents[spec.name] = build_agent(spec, cfg)
    yield
    agents.clear()


app = FastAPI(lifespan=lifespan)


class ChatRequest(BaseModel):
    query: str
    tools: list[dict]  
    models: list[str] | None = None  


async def _safe_predict(name: str, query: str, tools: list[dict]) -> dict:
    try:
        return await predict(agents[name], query, tools)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


@app.post("/chat")
async def chat(req: ChatRequest) -> dict[str, dict]:
    names = req.models or list(agents)
    results = await asyncio.gather(*(_safe_predict(n, req.query, req.tools) for n in names))
    return dict(zip(names, results))

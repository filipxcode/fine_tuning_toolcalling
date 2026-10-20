from fastapi import FastAPI
import asyncio
from pydantic import BaseModel
from .agents import _build_agent, run_agent
from .config import ApiConfig

app = FastAPI()
gemini_agent = _build_agent()
openai_agent = _build_agent()
cfg = ApiConfig()

class InputData(BaseModel):
    query: str
    tool_json: str

async def run_tasks(queries: list[str], tools_json: list[str]):
    semaphore = asyncio.Semaphore(cfg.max_concurrency)
    async def call_llms(query: str, tools_json: str, task_id: int):
        async with semaphore:
            try:
                print(f"Trying on call {task_id}")
                gemini_response, gemini_time = await run_agent(gemini_agent, query, tools_json)
                openai_response, openai_time = await run_agent(openai_agent, query, tools_json)
                return {
                    "task_id" : task_id,
                    "query": query,
                    "tools_json": tools_json,
                    "openai": {"response":openai_response, "latency": openai_time},
                    "gemini": {"response":gemini_response, "latency": gemini_time}
                }
            except Exception as e:
                print(f"Task {task_id} failed")
                raise
    tasks = [call_llms(q, t, i) for i, (q, t) in enumerate(zip(queries, tools_json))]
    results = await asyncio.gather(*tasks)
    return results
    
@app.post("/chat")
async def chat_models(input: list[InputData]):
    
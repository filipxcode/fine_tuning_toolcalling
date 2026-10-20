from pydantic_ai import Agent, RunContext, ToolDefinition, ExternalToolset
import json
from typing import Any
import time
from src.app.config import Config


async def _build_agent(cfg: Config):
    agent = Agent(model=cfg.model)

    @agent.instructions
    async def agent_instruction():
        prompt = R"""
        #Role
        You are senior finance agent responsible for supporting in daily finance tasks. 
        Your task is to identify user intention and call tool or tools in parallel if needed.
        
        #Rules
        Choose proper tools and fill the arguments, there is a posibility of non-call so tool call is not mandatory.
        Deeply understand user's question. Think step by step and give the result at the end.
        Do not use tools that you are not sure.
        """
        return prompt

    return agent

def extract_xlam_params(data: dict[str, Any]):
    properties = {}
    required = []
    for name, spec in data.items():
        properties[name] = {
            "type": spec.get("type", "string"),
            "description": spec.get("description", ""),
        }
        if "default" not in spec:
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}

def build_agent_tools(tools_json: str) -> ExternalToolset:
    tools = json.loads(tools_json)
    result = [
        ToolDefinition(
            name=t["name"],
            description=t["description"],
            parameters_json_schema=extract_xlam_params(t["parameters"])
        )
        for t in tools
    ]
    return result

async def run_agent(agent: Agent, query: str, tools_json: str) -> tuple[str, float]:
    toolset = build_agent_tools(tools_json)
    try:
        start_time = time.time()
        result = await agent.run(query, toolsets=[toolset])
        delta = time.time()-start_time
    except Exception as e:
        print(f"Error during calling agent {agent.name}")
    return result.output, delta
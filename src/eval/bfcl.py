import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

os.environ.setdefault("BFCL_PROJECT_ROOT", str(ROOT / "outputs" / "bfcl"))
os.environ["OPENAI_BASE_URL"] = os.getenv("BFCL_VLLM_BASE_URL", "http://127.0.0.2:8010/v1")
os.environ["OPENAI_API_KEY"] = "EMPTY"

from bfcl_eval.__main__ import cli
from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
from bfcl_eval.model_handler.api_inference.openai_completion import (
    OpenAICompletionsHandler,
)

LOCAL_MODELS = {
    "qwen1.5b-base": "Qwen2.5-1.5B-Instruct (bnb 4-bit)",
    "qwen1.5b-ft": "Qwen2.5-1.5B-Instruct QLoRA FT",
    "qwen7b-base": "Qwen2.5-7B-Instruct (bnb 4-bit)",
    "qwen0.5b-base": "Qwen2.5-0.5B-Instruct (bnb 4-bit)",
    "qwen0.5b-ft": "Qwen2.5-0.5B-Instruct QLoRA FT",
}

for name, display_name in LOCAL_MODELS.items():
    MODEL_CONFIG_MAPPING[name] = ModelConfig(
        model_name=name,
        display_name=display_name,
        url="https://huggingface.co/Qwen",
        org="Qwen",
        license="apache-2.0",
        model_handler=OpenAICompletionsHandler,
        input_price=None,
        output_price=None,
        is_fc_model=True,
        underscore_to_dot=True,
    )

if __name__ == "__main__":
    cli()

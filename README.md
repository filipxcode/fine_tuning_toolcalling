# Fine-tuning a small LLM for financial tool calling

Engineering thesis project.
A small open LLM (Qwen2.5-Instruct, QLoRA) is fine-tuned for function calling in the financial domain and compared with commercial models (OpenAI, Gemini) through a shared API.

## Data

- [Salesforce/xlam-function-calling-60k](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k)
- [MadeAgents/xlam-irrelevance-7.5k](https://huggingface.co/datasets/MadeAgents/xlam-irrelevance-7.5k)

## Setup

Python 3.12, dependencies managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

vLLM runs in a separate environment (`.venv-vllm`), because it requires a different PyTorch version than Unsloth.

API keys go to `.env` (not tracked).

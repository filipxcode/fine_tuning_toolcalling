import argparse
import asyncio
import json
import os
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from src.app.agents import build_agent, predict
from src.app.config import Config, ModelSpec
from src.utils.evaluation import user_query

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data_openai"
EVAL_DIR = ROOT / "outputs" / "eval"


def load_done(path: Path, test_data: list[dict]) -> set[int]:
    """idx juz zapisanych rekordow (wznawianie); sprawdza zgodnosc z testem"""
    if not path.exists():
        return set()
    done = set()
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            assert rec["query"] == user_query(test_data[rec["idx"]]), f"{path}: plik nie pasuje do danych"
            done.add(rec["idx"])
    return done


async def run_model(spec: ModelSpec, cfg: Config, test_data: list[dict], limit: int | None, out_dir: Path, concurrency: int | None):
    path = out_dir / f"preds_{spec.name}.jsonl"
    todo = [i for i in range(limit or len(test_data)) if i not in load_done(path, test_data)]
    print(f"{spec.name}: do zrobienia {len(todo)}")
    agent = build_agent(spec, cfg)
    semaphore = asyncio.Semaphore(concurrency or spec.max_concurrency)
    n_failed = 0

    async def one(idx: int, f):
        nonlocal n_failed
        record = test_data[idx]
        query = user_query(record)
        async with semaphore:
            try:
                out = await predict(agent, query, record["tools"])
            except Exception as e:
                n_failed += 1
                print(f"{spec.name} idx {idx}: {type(e).__name__}: {e}")
                return
        f.write(json.dumps({"idx": idx, "query": query, "model": spec.name, **out}, ensure_ascii=False) + "\n")
        f.flush()

    with open(path, "a") as f:
        await asyncio.gather(*(one(i, f) for i in todo))
    print(f"{spec.name}: zapisano {len(todo) - n_failed}, bledy {n_failed} -> {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="*", help="nazwy z Config.models(), domyslnie wszystkie")
    parser.add_argument("--vllm-models", nargs="*", default=[],
                        help="dodatkowe modele z serwera vLLM (nazwy adapterow z --lora-modules), np. warianty hiperparametrow")
    parser.add_argument("--split", choices=["test", "val"], default="test", help="val: dobor hiperparametrow")
    parser.add_argument("--limit", type=int, help="tylko pierwsze N rekordow (proba)")
    parser.add_argument("--latency", action="store_true",
                        help="pomiar latencji: wspolbieznosc 1, modele po kolei, wynik w outputs/eval/<split>_latency/")
    args = parser.parse_args()

    cfg = Config()
    unknown = set(args.models or []) - {s.name for s in cfg.models()}
    assert not unknown, f"nieznane modele {unknown}; adaptery z vLLM przez --vllm-models"
    specs = [s for s in cfg.models() if args.models is not None and s.name in args.models]
    if not args.models and not args.vllm_models:
        specs = cfg.models()
    specs += [ModelSpec(name=n, provider="vllm", model=n) for n in args.vllm_models]
    assert specs, f"brak modeli; dostepne: {[s.name for s in cfg.models()]} lub --vllm-models"
    with open(DATA_DIR / f"{args.split}_openai.jsonl") as f:
        test_data = [json.loads(line) for line in f if line.strip()]
    out_dir = EVAL_DIR / (f"{args.split}_latency" if args.latency else args.split)
    out_dir.mkdir(parents=True, exist_ok=True)

    async def run_all():
        if args.latency:
            for s in specs:
                await run_model(s, cfg, test_data, args.limit, out_dir, concurrency=1)
        else:
            await asyncio.gather(*(run_model(s, cfg, test_data, args.limit, out_dir, None) for s in specs))

    asyncio.run(run_all())


if __name__ == "__main__":
    main()

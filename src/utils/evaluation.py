import json
import re
from collections import Counter
from dataclasses import dataclass, field
import pandas as pd

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)


@dataclass
class Prediction:
    status: str
    calls: list = field(default_factory=list)
    extra_text: bool = False


def parse_label(tool_calls):
    """tool_calls z OpenAI -> lista {name, arguments}"""
    return [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for c in tool_calls or []]


def _text_status(content, no_call_reply):
    return "no_call" if (content or "").strip() == no_call_reply else "free_text"


def _valid_call(call):
    return isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)


def parse_raw_output(raw, no_call_reply):
    """surowy tekst z blokami <tool_call>"""
    blocks = TOOL_CALL_RE.findall(raw)
    if not blocks:
        return Prediction("parse_error" if "<tool_call>" in raw else _text_status(raw, no_call_reply))
    calls = []
    for block in blocks:
        try:
            call = json.loads(block.strip())
        except json.JSONDecodeError:
            return Prediction("parse_error")
        if not _valid_call(call):
            return Prediction("parse_error")
        calls.append({"name": call["name"], "arguments": call["arguments"]})
    return Prediction("calls", calls, bool(TOOL_CALL_RE.sub("", raw).strip()))


def parse_api_message(content, tool_calls, no_call_reply):
    """odpowiedz z API: content + tool_calls (arguments jako string JSON)"""
    if not tool_calls:
        if "<tool_call>" in (content or ""):
            return Prediction("parse_error")
        return Prediction(_text_status(content, no_call_reply))
    calls = []
    for c in tool_calls:
        try:
            call = {"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])}
        except (json.JSONDecodeError, KeyError, TypeError):
            return Prediction("parse_error")
        if not _valid_call(call):
            return Prediction("parse_error")
        calls.append(call)
    return Prediction("calls", calls, bool((content or "").strip()))


def norm_number(v):
    """5000.0 -> 5000"""
    if isinstance(v, dict):
        return {k: norm_number(x) for k, x in v.items()}
    if isinstance(v, list):
        return [norm_number(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def norm_value(v):
    if isinstance(v, dict):
        return {k: norm_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [norm_value(x) for x in v]
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return " ".join(str(v).lower().split())


def tool_defaults(tools):
    """{narzedzie: {parametr: default}}"""
    return {
        t["function"]["name"]: {k: p["default"] for k, p in t["function"]["parameters"]["properties"].items() if "default" in p}
        for t in tools
    }


def call_key(call, lenient=False, defaults=None):
    tool_defaults = (defaults or {}).get(call["name"], {})
    args = {}
    for k, v in call["arguments"].items():
        if k in tool_defaults and norm_value(v) == norm_value(tool_defaults[k]):
            continue
        args[k] = norm_value(v) if lenient else norm_number(v)
    return json.dumps({"name": call["name"], "arguments": args}, sort_keys=True, ensure_ascii=False)


def same_calls(pred, gold, lenient=False, defaults=None):
    # kolejnosc wywolan nie ma znaczenia
    key = lambda c: call_key(c, lenient, defaults)
    return Counter(map(key, pred)) == Counter(map(key, gold))


def arg_triples(calls, defaults=None):
    """trojki (narzedzie, parametr, wartosc) do arg F1, wartosci porownywane jak w exact_lenient"""
    triples = Counter()
    for call in calls:
        tool_defaults = (defaults or {}).get(call["name"], {})
        for k, v in call["arguments"].items():
            if k in tool_defaults and norm_value(v) == norm_value(tool_defaults[k]):
                continue
            triples[(call["name"], k, json.dumps(norm_value(v), sort_keys=True, ensure_ascii=False))] += 1
    return triples


def score(gold, pred, defaults=None):
    has_call = pred.status in ("calls", "parse_error")
    gold_args, pred_args = arg_triples(gold, defaults), arg_triples(pred.calls, defaults)
    return {
        "status": pred.status,
        "gold_n_calls": len(gold),
        "arg_tp": sum((gold_args & pred_args).values()),
        "arg_fp": sum((pred_args - gold_args).values()),
        "arg_fn": sum((gold_args - pred_args).values()),
        "exact_strict": pred.status in ("calls", "no_call") and same_calls(pred.calls, gold, defaults=defaults),
        "exact_lenient": (not has_call and not gold)
        or (pred.status == "calls" and same_calls(pred.calls, gold, lenient=True, defaults=defaults)),
        "extra_text": pred.extra_text,
    }


def to_prediction(rec, no_call_reply):
    # API zapisuje tool_calls, model lokalny tylko raw_output
    if "tool_calls" in rec:
        return parse_api_message(rec.get("raw_output"), rec["tool_calls"], no_call_reply)
    return parse_raw_output(rec["raw_output"], no_call_reply)


def user_query(record):
    return next(m["content"] for m in record["messages"] if m["role"] == "user")


def gold_calls(record):
    return parse_label(record["messages"][-1].get("tool_calls"))


def load_preds(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(preds, test_data, no_call_reply):
    """predykcje -> DataFrame, jeden wiersz na rekord"""
    rows = []
    for rec in sorted(preds, key=lambda r: r["idx"]):
        t = test_data[rec["idx"]]
        query = user_query(t)
        assert rec["query"] == query, f"idx {rec['idx']}: inne zapytanie niz w tescie"
        gold = gold_calls(t)
        pred = to_prediction(rec, no_call_reply)
        defaults = tool_defaults(t["tools"])
        rows.append({
            "idx": rec["idx"],
            "level": t.get("level"),
            "bfcl_category": t["bfcl_category"],
            "query": query,
            **score(gold, pred, defaults),
            "truncated": rec.get("truncated", rec.get("finish_reason") == "length"),
            "gold": gold,
            "pred": pred.calls,
            "raw_output": rec.get("raw_output"),
        })
    return pd.DataFrame(rows)


def arg_f1(df):
    """F1 po trojkach argumentow"""
    tp, fp, fn = df["arg_tp"].sum(), df["arg_fp"].sum(), df["arg_fn"].sum()
    if tp + fn == 0:
        return float("nan")
    return 2 * tp / (2 * tp + fp + fn)


def metric_value(df, metric):
    return arg_f1(df) if metric == "arg_f1" else df[metric].mean()


def compare(dfs, metric, by="bfcl_category"):
    """kategorie x modele dla jednej metryki, plus micro i macro"""
    cols = {}
    for name, df in dfs.items():
        by_cat = df.groupby(by).apply(lambda g: metric_value(g, metric))
        cols[name] = pd.concat([by_cat, pd.Series({"ALL (micro)": metric_value(df, metric), "ALL (macro)": by_cat.mean()})])
    return pd.DataFrame(cols).round(3)

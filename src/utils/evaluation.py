import json
import re
from collections import Counter
from dataclasses import dataclass, field
import pandas as pd

TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
METRICS = ["decision_ok", "names_ok", "exact_strict", "exact_lenient"]


@dataclass
class Prediction:
    status: str
    calls: list = field(default_factory=list)
    extra_text: bool = False


def parse_label(tool_calls):
    """tool_calls w formacie OpenAI -> lista {name, arguments}; pusta lista = no-call"""
    return [{"name": c["function"]["name"], "arguments": json.loads(c["function"]["arguments"])} for c in tool_calls or []]


def _text_status(content, no_call_reply):
    return "no_call" if (content or "").strip() == no_call_reply else "free_text"


def _valid_call(call):
    return isinstance(call, dict) and isinstance(call.get("name"), str) and isinstance(call.get("arguments"), dict)


def parse_raw_output(raw, no_call_reply):
    """Surowy tekst z blokami <tool_call>{...}</tool_call> z lokalnego modelu"""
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
    """model przez API: message.content i message.tool_calls (format OpenAI, arguments jako string JSON)"""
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
    """5000.0 -> 5000: w JSON to ta sama liczba (typ 'number'), roznica tylko w zapisie"""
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
    """narzedzia w formacie OpenAI -> {nazwa: {parametr: default}}"""
    return {
        t["function"]["name"]: {k: p["default"] for k, p in t["function"]["parameters"]["properties"].items() if "default" in p}
        for t in tools
    }


def call_key(call, lenient=False, defaults=None):
    """klucz do porownania wywolan; argument rowny wartosci domyslnej jak pominiety (jak w BFCL)"""
    tool_defaults = (defaults or {}).get(call["name"], {})
    args = {}
    for k, v in call["arguments"].items():
        if k in tool_defaults and norm_value(v) == norm_value(tool_defaults[k]):
            continue
        args[k] = norm_value(v) if lenient else norm_number(v)
    return json.dumps({"name": call["name"], "arguments": args}, sort_keys=True, ensure_ascii=False)


def same_calls(pred, gold, lenient=False, defaults=None):
    """multizbior wywolan, kolejnosc bez znaczenia"""
    key = lambda c: call_key(c, lenient, defaults)
    return Counter(map(key, pred)) == Counter(map(key, gold))


def arg_triples(calls, defaults=None):
    """trojki (narzedzie, parametr, wartosc) jak w slot F1; wartosc rowna domyslnej pominieta jak w call_key"""
    triples = Counter()
    for call in calls:
        tool_defaults = (defaults or {}).get(call["name"], {})
        for k, v in call["arguments"].items():
            if k in tool_defaults and norm_value(v) == norm_value(tool_defaults[k]):
                continue
            triples[(call["name"], k, json.dumps(norm_number(v), sort_keys=True, ensure_ascii=False))] += 1
    return triples


def score(gold, pred, defaults=None):
    has_call = pred.status in ("calls", "parse_error")
    gold_args, pred_args = arg_triples(gold, defaults), arg_triples(pred.calls, defaults)
    names_ok = Counter(c["name"] for c in pred.calls) == Counter(c["name"] for c in gold)
    return {
        "status": pred.status,
        "gold_n_calls": len(gold),
        "pred_n_calls": len(pred.calls),
        "decision_ok": has_call == bool(gold),
        "names_ok": float(names_ok) if gold else float("nan"),
        "arg_tp": sum((gold_args & pred_args).values()),
        "arg_fp": sum((pred_args - gold_args).values()),
        "arg_fn": sum((gold_args - pred_args).values()),
        "exact_strict": pred.status in ("calls", "no_call") and same_calls(pred.calls, gold, defaults=defaults),
        "exact_lenient": (not has_call and not gold)
        or (pred.status == "calls" and same_calls(pred.calls, gold, lenient=True, defaults=defaults)),
        "extra_text": pred.extra_text,
    }


def to_prediction(rec, no_call_reply):
    """rekord predykcji: z polem tool_calls (API) albo tylko raw_output (model lokalny)"""
    if "tool_calls" in rec:
        return parse_api_message(rec.get("raw_output"), rec["tool_calls"], no_call_reply)
    return parse_raw_output(rec["raw_output"], no_call_reply)


def user_query(record):
    """tresc pytania; test nie ma wiadomosci systemowej, train i val maja"""
    return next(m["content"] for m in record["messages"] if m["role"] == "user")


def gold_calls(record):
    return parse_label(record["messages"][-1].get("tool_calls"))


def load_preds(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(preds, test_data, no_call_reply):
    """predykcje z polem idx (indeks w test_data) -> DataFrame z metrykami per rekord"""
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
            "latency_s": rec.get("latency_s"),
            "truncated": rec.get("truncated", rec.get("finish_reason") == "length"),
            "gold": gold,
            "pred": pred.calls,
            "raw_output": rec.get("raw_output"),
        })
    return pd.DataFrame(rows)


def prf(tp, fp, fn):
    """precision, recall, F1; brak wartosci, gdy gold nie ma nic do znalezienia"""
    if tp + fn == 0:
        return float("nan"), float("nan"), float("nan")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def arg_f1(df):
    """mikro F1 argumentow (jak slot F1) po trojkach z arg_triples"""
    return prf(df["arg_tp"].sum(), df["arg_fp"].sum(), df["arg_fn"].sum())[2]


def decision_report(df):
    """decyzja wywolac / nie wywolac jako klasyfikacja binarna; klasa pozytywna: gold ma wywolania"""
    gold_call = df["gold_n_calls"] > 0
    pred_call = df["status"].isin(["calls", "parse_error"])
    tp = int((gold_call & pred_call).sum())
    fp = int((~gold_call & pred_call).sum())
    fn = int((gold_call & ~pred_call).sum())
    tn = int((~gold_call & ~pred_call).sum())
    precision, recall, f1 = prf(tp, fp, fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def metric_value(df, metric):
    return arg_f1(df) if metric == "arg_f1" else df[metric].mean()


def summarize(df, by):
    metrics = METRICS + ["arg_f1"]
    by_cat = pd.DataFrame({m: df.groupby(by).apply(lambda g: metric_value(g, m)) for m in metrics})
    by_cat["n"] = df.groupby(by).size()
    overall = pd.DataFrame({m: [metric_value(df, m)] for m in metrics}, index=["ALL (micro)"])
    overall["n"] = len(df)
    macro = by_cat[metrics].mean().to_frame("ALL (macro)").T
    macro["n"] = len(df)
    return pd.concat([by_cat, overall, macro]).round(3)


def compare(dfs, metric, by="bfcl_category"):
    """modele obok siebie: kategorie x modele dla jednej metryki, micro i macro"""
    cols = {}
    for name, df in dfs.items():
        by_cat = df.groupby(by).apply(lambda g: metric_value(g, metric))
        cols[name] = pd.concat([by_cat, pd.Series({"ALL (micro)": metric_value(df, metric), "ALL (macro)": by_cat.mean()})])
    return pd.DataFrame(cols).round(3)



def mcnemar(df_a, df_b, metric):
    """dokladny test McNemara (dwustronny test dwumianowy na parach niezgodnych), pary po idx"""
    from scipy.stats import binomtest

    pairs = df_a[["idx", metric]].merge(df_b[["idx", metric]], on="idx", suffixes=("_a", "_b"))
    assert len(pairs) == len(df_a) == len(df_b), "rozne zbiory rekordow"
    a, b = pairs[f"{metric}_a"].astype(bool), pairs[f"{metric}_b"].astype(bool)
    a_only, b_only = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
    return {"n": len(pairs), "a_only": a_only, "b_only": b_only, "p_value": round(float(p), 4)}


def wilson(k, n):
    """95% przedzial Wilsona dla proporcji k/n"""
    from scipy.stats import binomtest

    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="wilson")
    return float(ci.low), float(ci.high)


ERROR_TYPES = ["poprawne", "parse_error", "zbedne wywolanie", "brak wywolania", "liczba wywolan", "zla funkcja", "argumenty"]


def error_type(row, metric="exact_lenient"):
    """pierwsza pasujaca przyczyna bledu, w kolejnosci ERROR_TYPES"""
    if row[metric]:
        return "poprawne"
    if row["status"] == "parse_error":
        return "parse_error"
    if row["gold_n_calls"] == 0:
        return "zbedne wywolanie"
    if row["pred_n_calls"] == 0:
        return "brak wywolania"
    if row["names_ok"] != 1:
        return "liczba wywolan" if row["pred_n_calls"] != row["gold_n_calls"] else "zla funkcja"
    return "argumenty"

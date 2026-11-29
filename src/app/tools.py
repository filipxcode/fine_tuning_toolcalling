import json
from pathlib import Path

import httpx
from jsonschema import Draft202012Validator

CATALOG_PATH = Path(__file__).parent / "catalog.json"
FRANKFURTER_URL = "https://api.frankfurter.dev/v2"
COINGECKO_URL = "https://api.coingecko.com/api/v3"
TIMEOUT = 10 


def load_catalog() -> list[dict]:
    """narzedzia w formacie OpenAI"""
    return json.loads(CATALOG_PATH.read_text())


def get_json(url: str, params: dict) -> dict | list:
    response = httpx.get(url, params=params, timeout=TIMEOUT)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
    return response.json()


# --- kalkulatory (stopy jako ulamek, np. 0.05 = 5%, jak w gold xLAM) ---

def calculate_investment_return(initial_amount, interest_rate, num_years):
    final_amount = initial_amount * (1 + interest_rate) ** num_years
    return {"final_amount": round(final_amount, 2), "return": round(final_amount - initial_amount, 2)}


def monthly_mortgage_payment(loan_amount, annual_interest_rate, loan_term_years):
    # rata annuitetowa: L * r / (1 - (1 + r)^-n), r = stopa miesieczna, n = liczba rat
    r = annual_interest_rate / 12
    n = loan_term_years * 12
    payment = loan_amount / n if r == 0 else loan_amount * r / (1 - (1 + r) ** -n)
    return {"monthly_payment": round(payment, 2), "total_paid": round(payment * n, 2)}


# --- kursy walut (Frankfurter, v2) ---

def latest_rates(base="USD", currencies=None):
    params = {"base": base}
    if currencies:
        params["quotes"] = currencies
    rows = get_json(f"{FRANKFURTER_URL}/rates", params)
    return {"base": base.upper(), "rows": [{"date": r["date"], "quote": r["quote"], "rate": r["rate"]} for r in rows]}


def exchange(base="USD", to="EUR", int="1"):
    amount = float(int)
    data = get_json(f"{FRANKFURTER_URL}/rate/{base}/{to}", {})
    return {"amount": amount, "rate": data["rate"], "converted": round(amount * data["rate"], 2),
            "base": data["base"], "to": data["quote"], "date": data["date"]}


# --- kryptowaluty (CoinGecko, /simple/price po symbolu) ---

def coingecko_price(symbol: str, currencies: str, **extra) -> dict:
    params = {"symbols": symbol.lower(), "vs_currencies": currencies.lower(), **extra}
    data = get_json(f"{COINGECKO_URL}/simple/price", params)
    if symbol.lower() not in data:
        raise ValueError(f"unknown cryptocurrency symbol '{symbol}'")
    return data[symbol.lower()]


def short_ticker(market="global", crypto="ETH", fiats="USD,EUR"):
    data = coingecko_price(crypto, fiats, include_24hr_change="true")
    rows = []
    for fiat in fiats.lower().split(","):
        fiat = fiat.strip()
        if fiat in data:
            rows.append({"fiat": fiat.upper(), "price": data[fiat], "change_24h_pct": round(data.get(f"{fiat}_24h_change", 0), 2)})
    return {"crypto": crypto.upper(), "rows": rows}


def market_capitalization(symbol="BTC"):
    data = coingecko_price(symbol, "usd", include_market_cap="true")
    return {"symbol": symbol.upper(), "market_cap_usd": round(data["usd_market_cap"]), "price_usd": data["usd"]}


EXECUTORS = {
    "calculate_investment_return": calculate_investment_return,
    "monthly_mortgage_payment": monthly_mortgage_payment,
    "latest_rates": latest_rates,
    "exchange": exchange,
    "short_ticker": short_ticker,
    "market_capitalization": market_capitalization,
}


# --- walidacja i wykonanie ---

def validate_call(name: str, raw_args: str, schemas: dict[str, dict]) -> tuple[dict | None, list[str]]:
    """zwraca (argumenty, lista bledow); pusta lista = wywolanie poprawne"""
    if name not in schemas:
        return None, [f"unknown tool '{name}'"]
    try:
        args = json.loads(raw_args or "{}")
    except json.JSONDecodeError as e:
        return None, [f"arguments are not valid JSON: {e}"]
    if not isinstance(args, dict):
        return None, ["arguments must be a JSON object"]

    schema = schemas[name]
    errors = [f"unexpected argument '{key}'" for key in args if key not in schema["properties"]]
    for error in Draft202012Validator(schema).iter_errors(args):
        errors.append(error.message)
    return args, errors


def execute_call(name: str, args: dict, schemas: dict[str, dict]) -> dict:
    """wykonuje poprawne wywolanie; blad narzedzia lub API zwracany jako {'error': ...}"""
    full_args = {}
    for key, prop in schemas[name]["properties"].items():
        if key in args:
            full_args[key] = args[key]
        elif "default" in prop:
            full_args[key] = prop["default"]
    try:
        return {"result": EXECUTORS[name](**full_args), "arguments_used": full_args}
    except Exception as e: 
        return {"error": f"{type(e).__name__}: {e}", "arguments_used": full_args}

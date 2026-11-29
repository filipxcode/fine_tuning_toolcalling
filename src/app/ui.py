import json
import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("AGENT_API_URL", "http://127.0.0.1:8000")

EXAMPLES = [
    "What will 10000 dollars be worth after 5 years at an annual interest rate of 4%?",
    "What is the monthly payment on a 300000 mortgage at 6.5% over 30 years?",
    "Convert 2500 EUR to PLN.",
    "What are the latest exchange rates for USD against EUR and GBP?",
    "What is the market capitalization of ETH?",
    "Get the price of BTC in USD and PLN, and the market cap of SOL.",
    "Book me a flight to Paris for next Friday.",
]

STATUS_LABELS = {
    "executed": "Tools executed",
    "no_call": "No tool called",
    "invalid": "Invalid call, not executed",
}


@st.cache_data(ttl=10)
def get_health() -> dict:
    try:
        return httpx.get(f"{API_URL}/health", timeout=5).json()
    except httpx.HTTPError as e:
        return {"api_error": str(e)}


@st.cache_data
def get_tools() -> list[dict]:
    try:
        return httpx.get(f"{API_URL}/tools", timeout=5).json()
    except httpx.HTTPError:
        return []


def ask_agent(query: str) -> dict:
    try:
        response = httpx.post(f"{API_URL}/agent", json={"query": query}, timeout=120)
    except httpx.HTTPError as e:
        return {"error": f"API not reachable at {API_URL}: {e}"}
    if response.status_code != 200:
        return {"error": response.json().get("detail", response.text)}
    return response.json()


def label(key: str) -> str:
    text = key.replace("_", " ").capitalize()
    return text.replace(" pct", " %").replace(" usd", " (USD)")


def number(value: float) -> str:
    return f"{value:,}" if isinstance(value, int) else f"{value:,.2f}"


def show_result(result: dict):
    # liczby jako metryki, tabele 'rows' jako dataframe
    numbers = {k: v for k, v in result.items() if isinstance(v, (int, float))}
    texts = {k: v for k, v in result.items() if isinstance(v, str)}
    if numbers:
        columns = st.columns(len(numbers))
        for column, (key, value) in zip(columns, numbers.items()):
            column.metric(label(key), number(value))
    if texts:
        st.caption(" · ".join(f"{label(k)}: {v}" for k, v in texts.items()))
    rows = result.get("rows")
    if rows:
        table = pd.DataFrame(rows).rename(columns=label)
        st.dataframe(table, hide_index=True, width="stretch")


def show_call(call: dict, executed: bool):
    with st.container(border=True):
        st.markdown(f"**`{call['name'] or 'unparsed output'}`**")
        if call["arguments"] is not None:
            st.code(json.dumps(call["arguments"], indent=2), language="json")
        else:
            st.code(call["raw_arguments"], language="text")
        if call["errors"]:
            st.badge("Invalid call", color="red", icon=":material/close:")
            st.error("; ".join(call["errors"]))
            return
        st.badge("Valid call", color="green", icon=":material/check:")
        if not executed:
            return
        if "error" in call:
            st.error(f"Tool error: {call['error']}")
        else:
            show_result(call["result"])


def show_trace(trace: dict):
    if "error" in trace:
        st.error(trace["error"])
        return
    attempts = trace["attempts"]
    # pierwsza proba przy ponowieniu: zwinieta, z bledami walidacji
    if len(attempts) > 1:
        with st.expander("Attempt 1: invalid call, retried with the validation errors"):
            for call in attempts[0]["calls"]:
                show_call(call, executed=False)
    last = attempts[-1]
    st.caption(STATUS_LABELS[trace["status"]])
    if not last["calls"]:
        st.markdown(last["text"] or "_(empty response)_")
    for call in last["calls"]:
        show_call(call, executed=trace["status"] == "executed")
    tokens_in = sum(a["input_tokens"] for a in attempts)
    tokens_out = sum(a["output_tokens"] for a in attempts)
    st.caption(f"Model {trace['model']} · {len(attempts)} model call(s) · {tokens_in} input / {tokens_out} output tokens")


st.set_page_config(page_title="Finance tool-calling agent", page_icon=":material/payments:")

if "history" not in st.session_state:
    st.session_state.history = []  # lista (pytanie, slad)

with st.sidebar:
    st.header("Agent")
    health = get_health()
    if "api_error" in health:
        st.error(f"API not reachable at {API_URL}")
    elif health["vllm"]:
        st.success(f"Model {health['model']} is ready")
    else:
        st.warning(f"Model {health['model']} is not served by vLLM")
    st.caption("Each message is sent to the model on its own: the model was trained on single-turn requests.")

    st.subheader("Examples")
    for example in EXAMPLES:
        if st.button(example, width="stretch"):
            st.session_state.pending = example

    st.subheader(f"Tools ({len(get_tools())})")
    for tool in get_tools():
        function = tool["function"]
        with st.expander(function["name"]):
            st.write(function["description"])
            st.code(", ".join(function["parameters"]["properties"]), language="text")

    if st.button("Clear chat", type="tertiary"):
        st.session_state.history = []

st.title("Finance tool-calling agent")

for query, trace in st.session_state.history:
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        show_trace(trace)

query = st.chat_input("Ask about investments, mortgages, exchange rates or crypto") or st.session_state.pop("pending", None)
if query:
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        with st.spinner("Calling the model..."):
            trace = ask_agent(query)
        show_trace(trace)
    st.session_state.history.append((query, trace))

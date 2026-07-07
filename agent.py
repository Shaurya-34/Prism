import asyncio
import json
import os
import random
import time
import uuid
from datetime import date
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from openai import AsyncOpenAI

from sotis import SotisGuard

# API config ------------------------------------------------------------------
# Provider-agnostic: works with ANY OpenAI-compatible endpoint. Multiple keys
# are supported as "profiles" (provider + base_url + key + model), stored in a
# gitignored credentials.json. One profile is "active" at a time. Legacy single
# config in .env (LLM_API_KEY/LLM_BASE_URL/LLM_MODEL) is migrated on first use.
ENV_KEY = "LLM_API_KEY"
ENV_BASE_URL = "LLM_BASE_URL"
ENV_MODEL = "LLM_MODEL"
DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
_ENV_PATH = Path(__file__).with_name(".env")
_CRED_PATH = Path(__file__).with_name("credentials.json")

load_dotenv(_ENV_PATH)                          # populate os.environ from .env if present

# The client is built LAZILY: the app may collect credentials via its UI first.
client: AsyncOpenAI | None = None

# base_url host -> friendly provider name (for labels / .env migration).
_PROVIDER_BY_HOST = {
    "openrouter.ai": "OpenRouter", "api.openai.com": "OpenAI",
    "api.groq.com": "Groq", "api.together.xyz": "Together",
    "api.deepseek.com": "DeepSeek", "api.mistral.ai": "Mistral",
    "generativelanguage.googleapis.com": "Google",
}


def _read_store() -> dict:
    if _CRED_PATH.exists():
        try:
            data = json.loads(_CRED_PATH.read_text(encoding="utf-8"))
            data.setdefault("active", None)
            data.setdefault("profiles", [])
            return data
        except Exception:
            pass
    return {"active": None, "profiles": []}


# {"active": <id|None>, "profiles": [{id,label,provider,base_url,api_key,model}]}
_store: dict = _read_store()


def _save_store() -> None:
    _CRED_PATH.write_text(json.dumps(_store, indent=2), encoding="utf-8")


def get_active_profile() -> dict | None:
    return next((p for p in _store["profiles"] if p["id"] == _store.get("active")), None)


def active_id() -> str | None:
    return _store.get("active")


def list_profiles() -> list[dict]:
    return list(_store["profiles"])


def is_configured() -> bool:
    """True once an active profile with a key and model exists."""
    p = get_active_profile()
    return bool(p and p.get("api_key") and p.get("model"))


def get_api_key() -> str:
    p = get_active_profile()
    return p["api_key"] if p else ""


def get_base_url() -> str:
    p = get_active_profile()
    return p["base_url"] if p else DEFAULT_BASE_URL


def get_model() -> str:
    p = get_active_profile()
    return p["model"] if p else ""


def _new_client(key: str, base_url: str) -> AsyncOpenAI:
    # max_retries: the SDK retries 429/5xx with exponential backoff, which helps
    # ride out free-tier rate limits. X-Title just labels the app on the
    # OpenRouter dashboard; other providers ignore it.
    return AsyncOpenAI(
        api_key=key,
        base_url=base_url,
        max_retries=5,
        default_headers={"X-Title": "PRISM Research TUI"},
    )


def _rebuild_client() -> None:
    global client
    p = get_active_profile()
    client = _new_client(p["api_key"], p["base_url"]) if p else None


def ensure_client() -> AsyncOpenAI:
    """Build the client from the active profile if not already built."""
    global client
    if client is None:
        p = get_active_profile()
        if not p:
            raise RuntimeError("No active credential profile")
        client = _new_client(p["api_key"], p["base_url"])
    return client


def _provider_for(base_url: str) -> str:
    for host, name in _PROVIDER_BY_HOST.items():
        if host in base_url:
            return name
    return "Custom"


def _unique_label(provider: str) -> str:
    existing = {p["label"] for p in _store["profiles"]}
    n = 1
    while f"{provider} {n}" in existing:
        n += 1
    return f"{provider} {n}"


def add_profile(provider: str, base_url: str, key: str, model: str, persist: bool = True) -> dict:
    """Add a credential profile (auto-labeled e.g. 'Groq 2'), make it active,
    (re)build the client, and save."""
    prof = {
        "id": uuid.uuid4().hex[:8],
        "label": _unique_label(provider),
        "provider": provider,
        "base_url": base_url,
        "api_key": key,
        "model": model,
    }
    _store["profiles"].append(prof)
    _store["active"] = prof["id"]
    if persist:
        _save_store()
    _rebuild_client()
    return prof


def set_active(profile_id: str, persist: bool = True) -> None:
    if any(p["id"] == profile_id for p in _store["profiles"]):
        _store["active"] = profile_id
        if persist:
            _save_store()
        _rebuild_client()


def migrate_env_if_needed() -> None:
    """Seed a profile from legacy .env single-config if no profiles exist yet."""
    if _store["profiles"]:
        return
    key = os.environ.get(ENV_KEY)
    model = os.environ.get(ENV_MODEL)
    base = os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL
    if key and model:
        add_profile(_provider_for(base), base, key, model)


async def list_models(key: str, base_url: str) -> list[str]:
    """Fetch chat-capable model ids from an OpenAI-compatible endpoint.
    Runs in-process via the SDK — portable, no shelling out."""
    resp = await _new_client(key, base_url).models.list()
    return _filter_chat_models([m.id for m in resp.data])


# Substrings that mark a model as non-chat (best-effort across providers).
_NON_CHAT = (
    "embed", "whisper", "tts", "text-to-speech", "dall-e", "dalle",
    "moderation", "rerank", "stt", "speech", "audio", "image", "clip",
)


def _filter_chat_models(ids: list[str]) -> list[str]:
    kept = [i for i in ids if not any(bad in i.lower() for bad in _NON_CHAT)]
    return sorted(kept) or sorted(ids)   # fall back to all if the filter emptied it


# USD pricing per 1M tokens for the status-bar cost estimate. Defaults to 0;
# set these (or the env vars) for a paid model's real rates.
INPUT_COST_PER_1M = float(os.environ.get("INPUT_COST_PER_1M", "0"))
OUTPUT_COST_PER_1M = float(os.environ.get("OUTPUT_COST_PER_1M", "0"))

# ============================================================
# DATE
# ============================================================


def get_current_date():
    return date.today().strftime("%B %d, %Y")


# ============================================================
# TOOLS
# ============================================================


def web_search(query, max_results=5, retries=3):
    """Search the web, resilient to DuckDuckGo throttling. Retries with
    backoff + jitter (parallel subagents burst and get rate-limited otherwise),
    so a single throttled call doesn't leave a subagent with no data."""
    last_err = None
    for attempt in range(retries):
        try:
            results = list(DDGS().text(query, max_results=max_results))
            if results:
                return "\n\n".join(
                    f"{r['title']}\n{r['href']}\n{r['body']}" for r in results
                )
        except Exception as e:
            last_err = e
        if attempt < retries - 1:
            time.sleep(1.5 * (attempt + 1) + random.uniform(0, 1))  # backoff + jitter
    return f"No results found (search may be rate-limited{f': {last_err}' if last_err else ''})."


def fetch_page(url, max_chars=2000):
    try:
        response = httpx.get(
            url,
            timeout=10,
            follow_redirects=True,
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            },
        )
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        return text[:max_chars] if text else "No readable content found."
    except Exception as e:
        return f"Fetch failed: {e}"


# ============================================================
# REPORTING  (UI-agnostic status sink)
# ============================================================
# The pipeline reports progress by calling methods on a "reporter" object
# instead of print(). This decouples the agent logic from any front-end:
#   - ConsoleReporter reproduces the original terminal output (standalone use).
#   - The Textual app injects its own reporter that updates panel widgets.
# Any object with these methods works (duck-typed) — no UI import needed here.


class Reporter:
    """No-op base. Front-ends override the hooks they care about."""

    def set_task(self, task): ...
    def orchestrator_step(self, text, ok=True): ...
    async def ask_clarification(self, question):
        return ""

    def spawn_agents(self, subtasks): ...
    def agent_running(self, index): ...
    def agent_done(self, index, elapsed, result=None): ...
    def agent_meltdown(self, index, elapsed): ...
    def agent_error(self, index, message): ...
    def set_report(self, markdown): ...
    def add_usage(self, tokens, cost): ...


class ConsoleReporter(Reporter):
    """Reproduces the pipeline's original print()-based output."""

    def set_task(self, task):
        print(f"\n[ORCHESTRATOR] Task received: '{task}'")

    def orchestrator_step(self, text, ok=True):
        print(f"[ORCHESTRATOR] {'✓' if ok else '✗'} {text}")

    async def ask_clarification(self, question):
        return input(f"{question} ")

    def spawn_agents(self, subtasks):
        print(f"[ORCHESTRATOR] Spawning {len(subtasks)} subagents")
        for i, s in enumerate(subtasks):
            print(f"  → Subagent {i + 1}: {s[:60]}...")
        print()

    def agent_running(self, index):
        print(f"[Subagent {index}] STARTING")

    def agent_done(self, index, elapsed, result=None):
        print(f"[Subagent {index}] COMPLETE ✓ ({elapsed:.1f}s)")

    def agent_meltdown(self, index, elapsed):
        print(f"[Subagent {index}] MELTDOWN DETECTED — aborting ({elapsed:.1f}s)")

    def agent_error(self, index, message):
        print(f"[ERROR] Subagent {index}: {message}")

    def set_report(self, markdown):
        print("\nFinal answer:\n", markdown)

    def add_usage(self, tokens, cost):
        self._tokens = getattr(self, "_tokens", 0) + tokens
        self._cost = getattr(self, "_cost", 0.0) + cost


def _report_usage(reporter, response):
    """Feed a completion's token usage + estimated cost to the reporter.
    Safe to call with any provider — silently skips if usage is unavailable."""
    usage = getattr(response, "usage", None)
    if usage is None or reporter is None:
        return
    prompt = getattr(usage, "prompt_tokens", 0) or 0
    completion = getattr(usage, "completion_tokens", 0) or 0
    total = getattr(usage, "total_tokens", None) or (prompt + completion)
    cost = (prompt * INPUT_COST_PER_1M + completion * OUTPUT_COST_PER_1M) / 1_000_000
    reporter.add_usage(total, cost)


# ============================================================
# ORCHESTRATOR FUNCTIONS
# ============================================================


async def check_ambiguity(task, reporter=None):
    response = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are checking if a question is answerable as asked. Only flag ambiguity "
                    "if answering would require guessing something the user didn't specify AND "
                    "different guesses would give meaningfully different answers. "
                    "Do NOT flag ambiguity for questions that have one commonly accepted answer, "
                    "even if pedantic alternate conventions exist. "
                    "Examples that are NOT ambiguous: 'how many days in a leap year', "
                    "'what is 15 times 12', 'boiling point of water in celsius', "
                    "'how many continents are there' (answer 7, the standard model). "
                    'Respond only in JSON: {"ambiguous": false} or '
                    '{"ambiguous": true, "question": "..."}. No other text.'
                ),
            },
            {"role": "user", "content": task},
        ],
    )
    _report_usage(reporter, response)
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    return json.loads(raw)


async def decompose_tasks(task, reporter=None):
    response = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "Break the task into the minimum set of subtasks where EACH subtask "
                    "needs its own separate web search. Rule: one subtask per distinct "
                    "entity or aspect being asked about, and write each subtask as a "
                    "self-contained research query carrying the shared criteria/context.\n"
                    "- A comparison of two or more things ('compare X and Y', 'X vs Y') -> "
                    "one subtask PER thing (e.g. 'iPhone 16 camera, battery and price in "
                    "India 2026' AND 'Samsung Galaxy S25 camera, battery and price in India "
                    "2026'), NOT a single 'X vs Y' subtask.\n"
                    "- 'pros and cons of Z' -> one subtask for pros, one for cons.\n"
                    "- A single-entity factual question ('what is 15 times 12', 'how many "
                    "continents are there', 'iPhone 16 battery capacity') -> count=1.\n"
                    "Never add a subtask merely to 'verify' or 'double-check' another. "
                    "Use between 1 and 5 subtasks. "
                    "Respond only in JSON with keys subtask_1...subtask_n and 'count'. No other text."
                ),
            },
            {"role": "user", "content": task},
        ],
    )
    _report_usage(reporter, response)
    raw = response.choices[0].message.content.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    result = json.loads(raw)
    if "count" not in result:
        raise ValueError(f"Missing 'count' in orchestrator response: {result}")
    for i in range(1, result["count"] + 1):
        if f"subtask_{i}" not in result:
            raise ValueError(f"Missing subtask_{i} in orchestrator response: {result}")
    return result


async def merge_task(task, results, reporter=None):
    numbered = "\n\n".join([f"Subagent {i + 1}: {r}" for i, r in enumerate(results)])
    response = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    "You are an orchestrator. You have received outputs from multiple subagents "
                    "working on different parts of a task. Synthesize them into one coherent final answer."
                ),
            },
            {
                "role": "user",
                "content": f"Original task: {task}\n\n{numbered}",
            },
        ],
    )
    _report_usage(reporter, response)
    return response.choices[0].message.content


# ============================================================
# SUBAGENTS
# ============================================================


async def run_subagent_guarded(subtask, guard, index, reporter=None):
    reporter = reporter or ConsoleReporter()

    if not subtask or not isinstance(subtask, str):
        reporter.agent_error(index, "received invalid subtask")
        return None

    reporter.agent_running(index)
    started = time.perf_counter()

    current_date = get_current_date()
    search_results = await asyncio.to_thread(web_search, subtask)

    response = await client.chat.completions.create(
        model=get_model(),
        messages=[
            {
                "role": "system",
                "content": (
                    f"Today's date is {current_date}. You are a research assistant. "
                    "Use ONLY the information in the provided search results. "
                    "If the search results don't contain specific product names or facts, say so explicitly "
                    "rather than inventing details. Complete the given task in 3-4 sentences."
                ),
            },
            {
                "role": "user",
                "content": f"Task: {subtask}\n\nSearch results:\n{search_results}",
            },
        ],
    )
    _report_usage(reporter, response)
    result = response.choices[0].message.content

    meltdown = guard.watch("subagent_response", {"subtask": subtask}, result[:200])

    if meltdown:
        guard.reset()
        reporter.agent_meltdown(index, time.perf_counter() - started)
        return None

    reporter.agent_done(index, time.perf_counter() - started, result)
    return result


async def run_looping_subagent(subtask, guard):
    messages = [
        {"role": "system", "content": "You are a research assistant."},
        {"role": "user", "content": subtask},
    ]

    for step in range(10):
        response = await client.chat.completions.create(
            model=get_model(), messages=messages
        )
        result = response.choices[0].message.content

        meltdown = guard.watch(
            "subagent_response", {"step": step, "subtask": subtask}, result[:200]
        )

        print(f"[Step {step}] output: {result[:80]}...")

        if meltdown:
            print(f"[SOTIS] Meltdown caught at step {step}")
            guard.reset()
            return None

        messages.append({"role": "assistant", "content": result})
        messages.append(
            {
                "role": "user",
                "content": "continue your analysis further in 2 sentences only",
            }
        )

        if len(messages) > 5:
            messages = [messages[0]] + messages[-4:]

    return result


# ============================================================
# PIPELINE
# ============================================================


async def run_pipeline(task, reporter=None):
    reporter = reporter or ConsoleReporter()
    reporter.set_task(task)

    check = await check_ambiguity(task, reporter)

    if check.get("ambiguous"):
        reporter.orchestrator_step(
            "Task is ambiguous — awaiting clarification", ok=False
        )
        clarification = await reporter.ask_clarification(check["question"])
        task = f"{task} (clarification: {clarification})"
        reporter.set_task(task)
    else:
        reporter.orchestrator_step("Ambiguity check passed")

    subtasks = await decompose_tasks(task, reporter)
    count = subtasks["count"]
    reporter.orchestrator_step(f"Decomposed into {count} subtasks")

    subtask_list = [subtasks[f"subtask_{i + 1}"] for i in range(count)]
    reporter.spawn_agents(subtask_list)

    guards = [SotisGuard() for _ in range(count)]

    results = await asyncio.gather(
        *[
            run_subagent_guarded(subtask_list[i], guards[i], i + 1, reporter)
            for i in range(count)
        ]
    )

    if any(r is None for r in results):
        reporter.orchestrator_step(
            "One or more subagents failed — aborting merge", ok=False
        )
        return

    final = await merge_task(task, results, reporter)
    reporter.set_report(final)
    reporter.orchestrator_step("Merged final report")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    # Standalone CLI: uses the default ConsoleReporter (original behaviour).
    migrate_env_if_needed()
    if not is_configured():
        print(
            "Not configured. Run the TUI (python app.py) to choose a provider, key, "
            f"and model — or set {ENV_KEY} and {ENV_MODEL} (and optionally "
            f"{ENV_BASE_URL}) in .env."
        )
    else:
        ensure_client()
        asyncio.run(run_pipeline(task=input("Enter task: ")))

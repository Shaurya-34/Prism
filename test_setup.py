"""Setup + multi-key tests (offline)."""

import asyncio
import os

import agent
from app import ApiKeyModal, KeysModal, ModelPickerModal, ProviderModal, ResearchApp
from widgets import StatusBar

FAKE = ["z/embedding-3", "openai/gpt-4o-mini", "a/model", "m/whisper-1"]


def _no_disk():
    agent._save_store = lambda: None      # never write credentials.json in tests
    # clear any legacy .env config so migrate_env_if_needed() stays a no-op
    for var in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        os.environ.pop(var, None)


async def _wait(pilot, app, cls):
    for _ in range(30):
        await pilot.pause()
        if isinstance(app.screen, cls):
            return
    raise AssertionError(f"{cls.__name__} did not appear")


def test_filter_and_configured() -> None:
    kept = agent._filter_chat_models(FAKE)
    assert "z/embedding-3" not in kept and "m/whisper-1" not in kept  # non-chat dropped
    assert "openai/gpt-4o-mini" in kept and kept == sorted(kept)
    agent._store = {"active": None, "profiles": []}
    assert not agent.is_configured()
    print("filter/is_configured OK ->", kept)


async def test_setup_flow() -> None:
    _no_disk()
    agent._store = {"active": None, "profiles": []}
    agent.client = None

    async def fake_list(key, base_url):
        assert key == "sk-test" and base_url == "https://api.groq.com/openai/v1"
        return ["a/model", "openai/gpt-4o-mini"]

    agent.list_models = fake_list

    app = ResearchApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")                       # splash -> _startup -> setup

        await _wait(pilot, app, ProviderModal)
        app.screen.query_one("#provider-list").highlighted = 2   # Groq
        await pilot.press("enter")

        await _wait(pilot, app, ApiKeyModal)
        app.screen.query_one("#key-input").value = "sk-test"
        await pilot.press("enter")

        await _wait(pilot, app, ModelPickerModal)
        ml = app.screen.query_one("#model-list")
        ml.focus(); ml.highlighted = 0                   # "a/model"
        await pilot.press("enter")

        await app.workers.wait_for_complete()
        await pilot.pause()

        prof = agent.get_active_profile()
        assert prof and prof["provider"] == "Groq" and prof["label"] == "Groq 1", prof
        assert prof["model"] == "a/model", prof
        assert app.query_one(StatusBar).mode == "READY"
        print("setup-flow OK ->", prof["label"], prof["model"])


async def test_key_selection() -> None:
    _no_disk()
    agent._store = {"active": "a", "profiles": [
        {"id": "a", "label": "Groq 1", "provider": "Groq",
         "base_url": "u1", "api_key": "k1", "model": "m1"},
        {"id": "b", "label": "Groq 2", "provider": "Groq",
         "base_url": "u2", "api_key": "k2", "model": "m2"},
    ]}
    agent.client = None

    app = ResearchApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")                       # -> READY (active "a")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert agent.active_id() == "a"

        app.action_manage_keys()                         # `m`
        await _wait(pilot, app, KeysModal)
        kl = app.screen.query_one("#keys-list")
        kl.highlighted = 1                               # Groq 2
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()

        assert agent.active_id() == "b", agent.active_id()
        assert agent.get_model() == "m2"
        print("key-selection OK -> active:", agent.get_active_profile()["label"])


def main() -> None:
    test_filter_and_configured()
    asyncio.run(test_setup_flow())
    asyncio.run(test_key_selection())


main()

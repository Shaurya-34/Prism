"""Startup tests: configured -> READY; unconfigured -> setup (ProviderModal)."""

import asyncio
import os

import agent
from app import ProviderModal, ResearchApp
from widgets import StatusBar


def _set_config():
    agent._store = {"active": "t", "profiles": [{
        "id": "t", "label": "Test 1", "provider": "Test",
        "base_url": "https://example.test/v1", "api_key": "k", "model": "test/model",
    }]}
    agent.client = None


def _clear_config():
    for var in ("LLM_API_KEY", "LLM_MODEL", "LLM_BASE_URL"):
        os.environ.pop(var, None)
    agent._store = {"active": None, "profiles": []}
    agent.client = None


async def test_ready_when_configured() -> None:
    _set_config()
    app = ResearchApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")               # skip splash -> _startup
        await app.workers.wait_for_complete()
        await pilot.pause()
        status = app.query_one(StatusBar)
        assert status.mode == "READY", status.mode
        assert agent.client is not None          # client built from saved config
        print("configured-startup OK  -> mode:", status.mode)


async def test_setup_when_unconfigured() -> None:
    _clear_config()
    app = ResearchApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")               # skip splash -> _startup runs setup
        for _ in range(20):
            await pilot.pause()
            if isinstance(app.screen, ProviderModal):
                break
        else:
            raise AssertionError("provider modal did not appear when unconfigured")
        print("unconfigured-startup OK  -> ProviderModal shown")


def main() -> None:
    asyncio.run(test_ready_when_configured())
    asyncio.run(test_setup_when_unconfigured())


main()

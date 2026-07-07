"""Token/cost wiring (#2): _report_usage -> reporter.add_usage -> status bar."""

import asyncio

import agent
from app import ResearchApp, TuiReporter
from widgets import StatusBar


class _Usage:
    prompt_tokens = 1000
    completion_tokens = 500
    total_tokens = 1500


class _Response:
    usage = _Usage()


# expected cost = (1000*0.20 + 500*0.60) / 1e6 = 0.0005
EXPECTED_COST = (1000 * agent.INPUT_COST_PER_1M + 500 * agent.OUTPUT_COST_PER_1M) / 1_000_000


def test_console_reporter() -> None:
    r = agent.ConsoleReporter()
    agent._report_usage(r, _Response())
    agent._report_usage(r, _Response())  # accumulates
    assert r._tokens == 3000, r._tokens
    assert abs(r._cost - 2 * EXPECTED_COST) < 1e-9, r._cost
    # missing usage is a safe no-op
    agent._report_usage(r, object())
    assert r._tokens == 3000
    print("console usage OK  -> tokens:", r._tokens, "cost:", round(r._cost, 5))


async def test_tui_reporter() -> None:
    agent._store = {"active": "t", "profiles": [{
        "id": "t", "label": "Test 1", "provider": "Test",
        "base_url": "https://x/v1", "api_key": "k", "model": "test/model",
    }]}
    agent.client = None
    app = ResearchApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")
        await app.workers.wait_for_complete()
        await pilot.pause()

        status = app.query_one(StatusBar)
        status.tokens, status.cost = 0, 0.0
        reporter = TuiReporter(app)
        agent._report_usage(reporter, _Response())
        await pilot.pause()
        assert status.tokens == 1500, status.tokens
        assert abs(status.cost - EXPECTED_COST) < 1e-9, status.cost
        print("tui usage OK  -> tokens:", status.tokens, "cost:", round(status.cost, 5))


def main() -> None:
    test_console_reporter()
    asyncio.run(test_tui_reporter())


main()

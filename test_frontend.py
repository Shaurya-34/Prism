"""Tests for the frontend improvements (#1-#7)."""

import asyncio
import os

from textual.widgets import Footer

import agent
from app import AgentDetailModal, ResearchApp
from widgets import AgentCell, AgentsPanel, StatusBar, _SPINNER


def _boot():
    agent._store = {"active": "t", "profiles": [{
        "id": "t", "label": "Test 1", "provider": "Test",
        "base_url": "https://x/v1", "api_key": "k", "model": "test/model",
    }]}
    agent.client = None
    return ResearchApp()


async def test_wide() -> None:
    app = _boot()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")               # skip splash -> _startup (READY)
        await app.workers.wait_for_complete()
        await pilot.pause()

        # populate agents directly (no demo): 4 done + 1 meltdown
        agents = app.query_one(AgentsPanel)
        cells = agents.populate(["a", "b", "c", "d", "e"])
        await pilot.pause()
        for i, c in enumerate(cells):
            if i == 3:
                c.set_meltdown(1.0)
            else:
                c.set_done(1.0, result=f"findings for subtask {i + 1}")
        await pilot.pause()

        # #7 not narrow at 120 cols
        assert not app.query_one("#main").has_class("-narrow")

        # #2 progress subtitle (4 done + 1 meltdown = 5 terminal)
        assert agents.border_subtitle == "5/5 done", agents.border_subtitle

        # #1 footer docked below the status bar
        footer = app.query_one(Footer)
        status = app.query_one(StatusBar)
        assert footer.region.y > status.region.y, (footer.region, status.region)

        # #5 drill-down opens with the agent's full result
        done_cell = next(c for c in app.query(AgentCell) if c.status == "done")
        done_cell.post_message(AgentCell.Selected(done_cell))
        for _ in range(20):
            await pilot.pause()
            if isinstance(app.screen, AgentDetailModal):
                break
        else:
            raise AssertionError("detail modal did not open")
        assert done_cell.result and "findings" in done_cell.result
        app.screen.dismiss()
        await pilot.pause()

        # #4 coloured toast kind
        status.flash("hi", "success")
        assert status._msg_kind == "success"
        print("wide OK  ->  progress:", agents.border_subtitle, "| footer below status")


async def test_spinner_and_timer() -> None:
    app = _boot()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        await pilot.press("space")
        await app.workers.wait_for_complete()
        await pilot.pause()

        cells = app.query_one(AgentsPanel).populate(["only one subtask"])
        cell = cells[0]
        await pilot.pause()

        cell.set_running()                        # #3 spinner + #6 live timer
        await pilot.pause()
        assert cell._spin_timer is not None
        assert cell.border_title[0] in _SPINNER, repr(cell.border_title)
        before = cell._spin
        cell._tick()
        assert cell._spin != before               # spinner advances
        assert cell.border_subtitle.endswith("s")  # live elapsed shown

        cell.set_done(1.2, result="r")
        assert cell._spin_timer is None            # spinner stopped
        assert cell.border_title.startswith("✓")
        assert cell.border_subtitle == "1.2s"
        print("spinner/timer OK")


async def test_narrow() -> None:
    app = _boot()
    async with app.run_test(size=(60, 20)) as pilot:
        for _ in range(10):
            await pilot.pause()
            if app.query_one("#main").has_class("-narrow"):
                break
        else:
            raise AssertionError("narrow class not applied at 60 cols")
        print("narrow OK")


def main() -> None:
    asyncio.run(test_wide())
    asyncio.run(test_spinner_and_timer())
    asyncio.run(test_narrow())


main()

"""Tests for the export layer: the pure functions, then the in-UI flow."""

import asyncio
import os
from pathlib import Path

import agent
import export
from app import ExportModal, ResearchApp
from widgets import FinalReportPanel, StatusBar, TaskPanel

SAMPLE = """\
# Leap Year Report

A **leap year** has *366* days. Key points:

- February gains a 29th day
- Occurs every [4 years](https://example.com), mostly

## Rule
> Divisible by 4, except centuries not divisible by 400.
"""


def test_pure_functions() -> None:
    # filename sanitising
    fn = export.build_filename("How many days in a leap year?", "pdf")
    assert fn.endswith(".pdf")
    assert fn.startswith("how-many-days-in-a-leap-year-"), fn
    assert " " not in fn and "?" not in fn

    # plain-text stripping
    txt = export.markdown_to_text(SAMPLE)
    assert "#" not in txt and "**" not in txt and "*" not in txt
    assert "Leap Year Report" in txt
    assert "4 years" in txt and "https://example.com" not in txt  # link -> visible text
    assert "- February" not in txt and "February gains" in txt    # bullet symbol stripped

    # all three writers produce real files
    for fmt, minsize in (("md", 10), ("txt", 10), ("pdf", 400)):
        p = export.export_report(SAMPLE, "leap year test", fmt)
        assert p.exists() and p.stat().st_size > minsize, (fmt, p)
        assert p.parent == Path.home() / "agent-reports"
        p.unlink()  # clean up
    print("pure-function tests OK")


async def test_ui_flow() -> None:
    agent._store = {"active": "t", "profiles": [{
        "id": "t", "label": "Test 1", "provider": "Test",
        "base_url": "https://x/v1", "api_key": "k", "model": "test/model",
    }]}
    agent.client = None
    app = ResearchApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("space")  # skip splash -> _startup (READY)
        await app.workers.wait_for_complete()
        await pilot.pause()

        # simulate a completed run (no network): report + DONE + a task name
        status = app.query_one(StatusBar)
        app.query_one(FinalReportPanel).set_report(SAMPLE)
        app.query_one(TaskPanel).set_query("leap year test")
        status.mode = "DONE"
        await pilot.pause()

        # trigger export, pick PDF from the modal
        app.action_export()
        for _ in range(20):
            await pilot.pause()
            if isinstance(app.screen, ExportModal):
                break
        else:
            raise AssertionError("export modal never appeared")

        app.screen.query_one("#fmt-pdf").press()
        for _ in range(40):
            await pilot.pause()
            if status.message:
                break
        assert status.message.startswith("✓ Saved to"), status.message.encode("ascii", "replace")
        # locate + remove the file it reported
        saved = status.message.split("Saved to ", 1)[1].replace("~", str(Path.home()), 1)
        assert Path(saved).exists(), saved
        Path(saved).unlink()
        print("ui-flow test OK  -> saved and removed:", Path(saved).name)

        # guard: pressing e with no report should not export
        app.query_one(FinalReportPanel)._markdown = "*Waiting…*"
        status.mode = "RUNNING AGENTS"
        status.clear_message()
        app.action_export()
        await pilot.pause()
        assert "Nothing to export" in status.message, status.message
        print("guard test OK  ->", status.message)


def main() -> None:
    test_pure_functions()
    asyncio.run(test_ui_flow())


main()

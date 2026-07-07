"""Headless test of the UI<->pipeline bridge (no network / no agent deps).

Drives a TuiReporter directly against a running app and exercises the modal,
so we validate the wiring without calling the real LLM pipeline.
"""

import asyncio
import os

import agent
from app import ResearchApp, TuiReporter
from widgets import AgentCell, FinalReportPanel, StatusBar, TaskPanel


async def main() -> None:
    agent._store = {"active": "t", "profiles": [{
        "id": "t", "label": "Test 1", "provider": "Test",
        "base_url": "https://x/v1", "api_key": "k", "model": "test/model",
    }]}
    agent.client = None
    app = ResearchApp()
    async with app.run_test() as pilot:
        await pilot.pause()
        await pilot.press("space")             # skip splash -> _startup (READY)
        await app.workers.wait_for_complete()
        await pilot.pause()

        r = TuiReporter(app)

        # orchestrator + task
        r.set_task("energy storage 2030")
        r.orchestrator_step("Ambiguity check passed")
        r.orchestrator_step("Decomposed into 3 subtasks")

        # agents
        r.spawn_agents(["alpha", "beta", "gamma"])
        r.agent_running(1); r.agent_done(1, 2.0)
        r.agent_running(2); r.agent_meltdown(2, 0.3)
        r.agent_running(3); r.agent_done(3, 1.1)
        r.set_report("# Final\nMerged answer.")
        await pilot.pause()

        cells = list(app.query(AgentCell))
        assert app.query_one(TaskPanel).query == "energy storage 2030"
        assert len(cells) == 3, len(cells)
        assert [c.status for c in cells] == ["done", "meltdown", "done"]
        assert app.query_one(StatusBar).meltdowns == 1
        assert app.query_one(StatusBar).mode == "DONE"

        # modal-backed clarification (replaces blocking input()).
        # push_screen_wait needs an active worker — exactly how the real
        # pipeline reaches it (inside the prompt_and_run @work worker).
        from app import PromptModal  # local import to keep top clean

        worker = app.run_worker(r.ask_clarification("Which region?"))
        for _ in range(20):  # let the worker push + mount the modal
            await pilot.pause()
            if isinstance(app.screen, PromptModal):
                break
        else:
            raise AssertionError(
                f"prompt modal never appeared; worker.state={worker.state}"
            )
        # query the modal screen itself, not the base screen underneath
        app.screen.query_one("#prompt-input").value = "Europe"
        await pilot.press("enter")
        await worker.wait()
        answer = worker.result
        assert answer == "Europe", answer

        print("bridge OK  cells:", [c.status for c in cells],
              "meltdowns:", app.query_one(StatusBar).meltdowns,
              "clarification:", answer)


asyncio.run(main())

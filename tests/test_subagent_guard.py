"""Sotis guarding of multi-step subagents: every tool call is watched, a looping
subagent trips the guard and still returns an answer, a healthy one doesn't."""

import asyncio
import json

import agent
from sotis import SotisGuard


class _Msg:
    def __init__(self, content):
        self.content = content


class _Choice:
    def __init__(self, content):
        self.message = _Msg(content)


class _Response:
    usage = None

    def __init__(self, content):
        self.choices = [_Choice(content)]


class _FakeClient:
    """Plays back scripted replies; the final-answer call gets a plain string."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.chat = self
        self.completions = self

    async def create(self, model, messages):
        if "Evidence:" in messages[-1]["content"]:
            return _Response("final answer from evidence")
        return _Response(self.replies.pop(0))


class _Reporter(agent.Reporter):
    def __init__(self):
        self.events = []

    def agent_done(self, index, elapsed, result=None):
        self.events.append("done")

    def agent_meltdown(self, index, elapsed):
        self.events.append("meltdown")


class _CountingGuard(SotisGuard):
    def __init__(self):
        super().__init__()
        self.calls = []

    def watch(self, tool_name, tool_args=None, result_summary=None, subtask_id=None):
        self.calls.append((tool_name, tool_args))
        return super().watch(tool_name, tool_args, result_summary, subtask_id)


def _search(q):
    return json.dumps({"action": "search", "query": q})


async def test_looping_subagent_trips_guard() -> None:
    agent.web_search = lambda q, **kw: "same results"
    # The model keeps re-running the identical search.
    agent.client = _FakeClient([_search("iphone 16 price india")] * 10)
    guard, reporter = _CountingGuard(), _Reporter()

    answer = await agent.run_subagent_guarded("iphone 16 price india", guard, 1, reporter)

    assert len(guard.calls) >= 3, guard.calls
    assert reporter.events == ["meltdown"], reporter.events
    assert answer == "final answer from evidence", answer
    print("looping OK  -> watch calls:", len(guard.calls), "events:", reporter.events)


async def test_healthy_subagent_does_not_trip() -> None:
    agent.web_search = lambda q, **kw: f"results for {q}"
    agent.fetch_page = lambda url, **kw: "page text"
    agent.client = _FakeClient([
        _search("iphone 16 battery capacity mah"),
        json.dumps({"action": "fetch", "url": "https://example.com/specs"}),
        json.dumps({"action": "answer", "text": "The iPhone 16 has a 3561 mAh battery."}),
    ])
    guard, reporter = _CountingGuard(), _Reporter()

    answer = await agent.run_subagent_guarded("iphone 16 camera and battery", guard, 1, reporter)

    assert [c[0] for c in guard.calls] == ["web_search", "web_search", "fetch_page"], guard.calls
    assert reporter.events == ["done"], reporter.events
    assert answer == "The iPhone 16 has a 3561 mAh battery.", answer
    print("healthy OK  -> watch calls:", len(guard.calls), "events:", reporter.events)


async def test_plain_text_reply_still_answers() -> None:
    agent.web_search = lambda q, **kw: "results"
    agent.client = _FakeClient(["There are 7 continents."])
    guard, reporter = _CountingGuard(), _Reporter()

    answer = await agent.run_subagent_guarded("how many continents", guard, 1, reporter)

    assert answer == "There are 7 continents.", answer
    assert reporter.events == ["done"], reporter.events
    print("plain-text OK")


def main() -> None:
    asyncio.run(test_looping_subagent_trips_guard())
    asyncio.run(test_healthy_subagent_does_not_trip())
    asyncio.run(test_plain_text_reply_still_answers())


main()

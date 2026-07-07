"""Custom widgets for the research-pipeline TUI.

These are deliberately dumb display widgets: they hold reactive state and know
how to render themselves, but they contain NO pipeline logic. Your orchestrator
code drives them by calling the small public methods on each widget
(``add_step``, ``set_running``, ``set_done`` ...). See app.py for the hook points.
"""

from __future__ import annotations

import time

from textual.containers import Container, VerticalScroll
from textual.message import Message
from textual.reactive import reactive
from textual.widgets import Markdown, RichLog, Static

# --- status vocabulary shared with the pipeline ------------------------------

GLYPHS = {
    "queued": "○",    # ○
    "running": "●",   # ●
    "done": "✓",      # ✓
    "meltdown": "✗",  # ✗
}
STATES = tuple(GLYPHS)
_TERMINAL = ("done", "meltdown")           # finished states, for progress counting
_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"                     # braille spinner for running agents (#3)


def _truncate(text: str, width: int = 40) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: width - 1] + "…"


# --- Task panel --------------------------------------------------------------

class TaskPanel(Static):
    """Single-line, read-only display of the user's input query."""

    query = reactive("", layout=False)

    def on_mount(self) -> None:
        self.border_title = "Task"

    def watch_query(self, value: str) -> None:
        self.update(_truncate(value, 200) if value else "[dim]no query yet[/dim]")

    def set_query(self, text: str) -> None:
        self.query = text


# --- Orchestrator panel ------------------------------------------------------

class OrchestratorLog(RichLog):
    """Append-only log of ambiguity-check / decomposition steps."""

    def __init__(self, **kwargs) -> None:
        # markup=True so console markup in add_step() renders, not prints raw.
        super().__init__(markup=True, **kwargs)

    def on_mount(self) -> None:
        self.border_title = "Orchestrator"
        self.can_focus = False

    def add_step(self, text: str, ok: bool = True) -> None:
        glyph = GLYPHS["done"] if ok else GLYPHS["meltdown"]
        colour = "green" if ok else "red"
        self.write(f"[{colour}]{glyph}[/{colour}] {text}")

    def clear_log(self) -> None:
        self.clear()


# --- Agents grid -------------------------------------------------------------

class AgentCell(Static):
    """One subagent. Animated spinner + live elapsed while running (#3, #6),
    final glyph + elapsed when done, and clickable for a detail view (#5)."""

    status = reactive("queued", layout=False)
    elapsed = reactive[float | None](None, layout=False)

    class Selected(Message):
        """Posted when the cell is clicked or activated with Enter (#5)."""
        def __init__(self, cell: "AgentCell") -> None:
            self.cell = cell
            super().__init__()

    def __init__(self, agent_num: int, desc: str) -> None:
        super().__init__(classes="agent-cell")
        self.agent_num = agent_num
        self.desc = desc
        self.result: str | None = None      # full subagent output, for drill-down
        self.can_focus = True               # so Enter/Tab work (#5)
        self._start: float | None = None
        self._spin = 0
        self._spin_timer = None

    def on_mount(self) -> None:
        self._refresh_border()
        self.update(_truncate(self.desc))

    # -- reactive plumbing ----------------------------------------------------
    def watch_status(self, value: str) -> None:
        for state in STATES:
            self.set_class(value == state, f"-{state}")

        # spinner + live-timer lifecycle
        if value == "running":
            self._spin = 0
            if self._spin_timer is None:
                self._spin_timer = self.set_interval(0.1, self._tick)
        elif self._spin_timer is not None:
            self._spin_timer.stop()
            self._spin_timer = None

        self._refresh_border()
        # let the Agents panel update its "done/total" progress (#2)
        if isinstance(self.parent, AgentsPanel):
            self.parent.refresh_progress()

    def watch_elapsed(self, _value: float | None) -> None:
        self._refresh_border()

    def _tick(self) -> None:
        self._spin = (self._spin + 1) % len(_SPINNER)
        self._refresh_border()  # advances spinner AND the live elapsed time

    def _refresh_border(self) -> None:
        glyph = _SPINNER[self._spin] if self.status == "running" else GLYPHS[self.status]
        self.border_title = f"{glyph} Agent {self.agent_num}"
        self.border_subtitle = self._subtitle()

    def _subtitle(self) -> str:
        if self.status == "running" and self._start is not None:
            return f"{time.monotonic() - self._start:.1f}s"   # live (#6)
        if self.elapsed is not None:
            return f"{self.elapsed:.1f}s"
        return ""

    # -- public API the pipeline calls ---------------------------------------
    def set_queued(self) -> None:
        self.status = "queued"

    def set_running(self) -> None:
        self._start = time.monotonic()
        self.status = "running"

    def set_done(self, elapsed: float, result: str | None = None) -> None:
        self.result = result
        self.elapsed = elapsed
        self.status = "done"

    def set_meltdown(self, elapsed: float | None = None, result: str | None = None) -> None:
        self.result = result
        self.elapsed = elapsed
        self.status = "meltdown"

    # -- interaction (#5 drill-down) -----------------------------------------
    def on_click(self) -> None:
        self.post_message(self.Selected(self))

    def on_key(self, event) -> None:
        if event.key == "enter":
            self.post_message(self.Selected(self))
            event.stop()


class AgentsPanel(Container):
    """Bordered grid container that holds one AgentCell per subtask.
    Tracks completion progress in its border subtitle (#2)."""

    def on_mount(self) -> None:
        self.border_title = "Agents"

    def populate(self, subtasks: list[str]) -> list[AgentCell]:
        """(Re)build the grid from a list of subtask descriptions.
        Returns the AgentCell widgets so the caller can address them by index."""
        self.remove_children()
        cells = [AgentCell(i + 1, desc) for i, desc in enumerate(subtasks)]
        self.mount_all(cells)
        self._set_progress(0, len(cells))
        return cells

    def refresh_progress(self) -> None:
        cells = list(self.query(AgentCell))
        done = sum(1 for c in cells if c.status in _TERMINAL)
        self._set_progress(done, len(cells))

    def _set_progress(self, done: int, total: int) -> None:
        self.border_subtitle = f"{done}/{total} done" if total else ""


# --- Final report ------------------------------------------------------------

class FinalReportPanel(VerticalScroll):
    """Large scrollable panel that renders the merged answer as markdown."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._markdown = ""  # source markdown, kept so it can be exported

    def compose(self):
        yield Markdown("*Waiting for final report…*", id="report-md")

    def on_mount(self) -> None:
        self.border_title = "Final Report"

    def set_report(self, markdown: str) -> None:
        self._markdown = markdown
        self.query_one("#report-md", Markdown).update(markdown)

    def get_markdown(self) -> str:
        """The raw markdown last shown (for export). Placeholder strings that
        start with '*' don't count as real report content."""
        text = self._markdown.strip()
        return "" if text.startswith("*") and text.endswith("*") else self._markdown


# --- Status bar --------------------------------------------------------------

class StatusBar(Static):
    """Persistent bottom bar: app mode | Sotis meltdowns caught | token/cost."""

    mode = reactive("IDLE", layout=False)
    meltdowns = reactive(0, layout=False)
    tokens = reactive(0, layout=False)
    cost = reactive(0.0, layout=False)
    message = reactive("", layout=False)  # transient toast (export result, etc.)

    _flash_timer = None
    _msg_kind = "info"
    # Success toast in black; error in Nord red (#4).
    _KIND_STYLE = {"info": "", "success": "b black", "error": "b #BF616A"}

    def render(self) -> str:
        if self.message:
            style = self._KIND_STYLE.get(self._msg_kind, "")
            return f"[{style}]{self.message}[/]" if style else self.message
        return (
            f"[b]MODE[/b] {self.mode}"
            f"   │   [b]Meltdowns caught[/b] {self.meltdowns}"
            f"   │   [b]Tokens[/b] {self.tokens:,} (~${self.cost:.4f})"
        )

    def flash(self, text: str, kind: str = "info", timeout: float = 5.0) -> None:
        """Show a temporary message that auto-clears after `timeout` seconds.
        `kind` is 'info' | 'success' | 'error' and controls the colour."""
        if self._flash_timer is not None:
            self._flash_timer.stop()
        self._msg_kind = kind
        self.message = text
        self._flash_timer = self.set_timer(timeout, self.clear_message)

    def clear_message(self) -> None:
        if self._flash_timer is not None:
            self._flash_timer.stop()
            self._flash_timer = None
        self.message = ""

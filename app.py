"""research_tui — Textual front-end for the multi-agent research pipeline.

Layout is rovr-inspired: a Vertical root, panels with labels baked into their
borders, a docked status bar, and a Grid arrangement for the panels.

This module is the UI layer ONLY. The pipeline lives in agent.py and is driven
through a `reporter` object (see TuiReporter below): the pipeline calls
reporter methods, the reporter updates widgets. The pipeline never imports
Textual, and the UI never touches agent logic.

Keys:  n = run a real research task   d = replay the demo   q = quit
"""

from __future__ import annotations

import asyncio

from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Input, Label, OptionList, Static

import export
from logsetup import get_logger
from splash import SplashScreen

log = get_logger()
from widgets import (
    AgentCell,
    AgentsPanel,
    FinalReportPanel,
    OrchestratorLog,
    StatusBar,
    TaskPanel,
)

# agent.py is a sibling module. The import is guarded so the TUI (and the demo)
# still load even if the pipeline's heavy deps (openai, sotis, ddgs, ...) aren't
# installed in this environment.
try:
    import agent
    _AGENT_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on environment
    agent = None  # type: ignore[assignment]
    _AGENT_IMPORT_ERROR = exc


# ---------------------------------------------------------------------------
READY_HINT = "*Press **n** to start a research task.*"

# Curated OpenAI-compatible providers -> base URL. "__custom__" prompts for one.
PROVIDERS = [
    ("OpenAI", "https://api.openai.com/v1"),
    ("OpenRouter", "https://openrouter.ai/api/v1"),
    ("Groq", "https://api.groq.com/openai/v1"),
    ("Together", "https://api.together.xyz/v1"),
    ("DeepSeek", "https://api.deepseek.com/v1"),
    ("Mistral", "https://api.mistral.ai/v1"),
    ("Google (OpenAI-compat)", "https://generativelanguage.googleapis.com/v1beta/openai/"),
    ("Custom URL…", "__custom__"),
]


# ===========================================================================
# SETUP MODALS  (Provider -> API key -> Model)
# ===========================================================================
class ProviderModal(ModalScreen[str]):
    """Pick a provider. Returns the provider name (mapped to a base URL by the
    caller), or "" if cancelled."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="provider-box"):
            yield Label("Choose your API provider:", id="provider-q")
            yield OptionList(*[name for name, _ in PROVIDERS], id="provider-list")

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(PROVIDERS[event.option_index][0])

    def action_cancel(self) -> None:
        self.dismiss("")


class KeysModal(ModalScreen[str]):
    """Select which saved credential profile is active, or add a new one.
    Returns a profile id, the ADD sentinel, or "" if cancelled."""

    ADD = "__add__"
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, profiles: list[dict], active_id: str | None) -> None:
        super().__init__()
        self._profiles = profiles
        self._active = active_id
        self._ids: list[str] = []

    def compose(self) -> ComposeResult:
        options: list[str] = []
        for p in self._profiles:
            mark = "● " if p["id"] == self._active else "  "
            options.append(f"{mark}{p['label']}  —  {p['model']}")
            self._ids.append(p["id"])
        options.append("＋ Add new key…")
        self._ids.append(self.ADD)
        with Vertical(id="keys-box"):
            yield Label("API keys — select the active one, or add a new key:", id="keys-q")
            yield OptionList(*options, id="keys-list")

    def on_mount(self) -> None:
        self.query_one(OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(self._ids[event.option_index])

    def action_cancel(self) -> None:
        self.dismiss("")


class ApiKeyModal(ModalScreen[str]):
    """Masked key entry. Saved to a local .env (gitignored)."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="key-box"):
            yield Label("Enter your API key", id="key-q")
            yield Input(placeholder="paste key…", password=True, id="key-input")
            yield Label("Saved to a local .env file (gitignored).", id="key-note")

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss("")


class ModelPickerModal(ModalScreen[str]):
    """Searchable list of the models available under the entered key."""

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, models: list[str]) -> None:
        super().__init__()
        self._models = models

    def compose(self) -> ComposeResult:
        with Vertical(id="model-box"):
            yield Label(f"Select a model — {len(self._models)} available (type to filter):", id="model-q")
            yield Input(placeholder="filter…", id="model-filter")
            yield OptionList(*self._models, id="model-list")

    def on_mount(self) -> None:
        self.query_one("#model-filter", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        q = event.value.lower()
        options = [m for m in self._models if q in m.lower()]
        ol = self.query_one("#model-list", OptionList)
        ol.clear_options()
        ol.add_options(options)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.query_one("#model-list", OptionList).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(str(event.option.prompt))

    def action_cancel(self) -> None:
        self.dismiss("")


# ===========================================================================
# CLARIFICATION / TASK-INPUT MODAL
#
# Replaces the pipeline's blocking input(). A ModalScreen yields control back
# to the event loop while the user types, then resolves the awaiting coroutine
# with the submitted value via dismiss(). Escape cancels (returns "").
# ===========================================================================
class PromptModal(ModalScreen[str]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, question: str, placeholder: str = "Type your answer…") -> None:
        super().__init__()
        self.question = question
        self.placeholder = placeholder

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-box"):
            yield Label(self.question, id="prompt-q")
            yield Input(placeholder=self.placeholder, id="prompt-input")

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def action_cancel(self) -> None:
        self.dismiss("")


# ===========================================================================
# EXPORT FORMAT PICKER
#
# Returns 'md' | 'txt' | 'pdf' via dismiss(), or "" if cancelled.
# ===========================================================================
class ExportModal(ModalScreen[str]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def compose(self) -> ComposeResult:
        with Vertical(id="export-box"):
            yield Label("Export final report as:", id="export-q")
            with Horizontal(id="export-btns"):
                yield Button("Markdown", id="fmt-md", variant="primary")
                yield Button("Plain Text", id="fmt-txt")
                yield Button("PDF", id="fmt-pdf")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        # button ids are "fmt-md" / "fmt-txt" / "fmt-pdf"
        self.dismiss(event.button.id.split("-", 1)[1])

    def action_cancel(self) -> None:
        self.dismiss("")


# ===========================================================================
# AGENT DETAIL (#5 drill-down)
#
# Read-only modal showing the full subtask + result for one agent cell.
# ===========================================================================
class AgentDetailModal(ModalScreen):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("enter", "close", "Close"),
    ]

    def __init__(self, cell: AgentCell) -> None:
        super().__init__()
        self._cell = cell

    def compose(self) -> ComposeResult:
        c = self._cell
        elapsed = f"{c.elapsed:.1f}s" if c.elapsed is not None else "—"
        with Vertical(id="detail-box"):
            yield Label(f"Agent {c.agent_num}  ·  {c.status}  ·  {elapsed}", id="detail-head")
            yield Label("Subtask", classes="detail-label")
            yield Static(c.desc, id="detail-subtask")
            yield Label("Result", classes="detail-label")
            with VerticalScroll(id="detail-result"):
                yield Static(c.result or "[dim]no result — agent did not complete[/dim]")

    def action_close(self) -> None:
        self.dismiss()


# ===========================================================================
# TUI REPORTER
#
# The bridge between agent.py and the widgets. It implements the same method
# surface as agent.Reporter (duck-typed — it does NOT need to import agent, so
# the UI still works even if agent failed to import).
#
# ASYNC SAFETY: every method here is called from inside pipeline coroutines
# that run as a Textual worker on the app's single event loop (see
# run_real_pipeline). Concurrent subagents from asyncio.gather() are cooperative
# tasks on that same loop — only one runs between awaits — so these synchronous
# widget mutations can never interleave mid-update. No locks required. (The only
# thread in the pipeline is web_search via asyncio.to_thread, and it touches no
# widgets.) If you ever move the pipeline onto a real OS thread, wrap these in
# self.app.call_from_thread(...) instead.
# ===========================================================================
class TuiReporter:
    def __init__(self, app: "ResearchApp") -> None:
        self.app = app
        self.cells: list = []

    def _status(self) -> StatusBar:
        return self.app.query_one(StatusBar)

    # -- orchestrator ---------------------------------------------------------
    def set_task(self, task: str) -> None:
        self.app.query_one(TaskPanel).set_query(task)

    def orchestrator_step(self, text: str, ok: bool = True) -> None:
        self.app.query_one(OrchestratorLog).add_step(text, ok=ok)

    async def ask_clarification(self, question: str) -> str:
        self._status().mode = "AWAITING INPUT"
        answer = await self.app.push_screen_wait(PromptModal(question))
        self._status().mode = "ORCHESTRATING"
        return answer or ""

    # -- agents ---------------------------------------------------------------
    def spawn_agents(self, subtasks: list[str]) -> None:
        self.cells = self.app.query_one(AgentsPanel).populate(subtasks)
        self._status().mode = "RUNNING AGENTS"

    def agent_running(self, index: int) -> None:
        self.cells[index - 1].set_running()

    def agent_done(self, index: int, elapsed: float, result: str | None = None) -> None:
        self.cells[index - 1].set_done(elapsed, result)

    def agent_meltdown(self, index: int, elapsed: float) -> None:
        self.cells[index - 1].set_meltdown(elapsed)
        self._status().meltdowns += 1

    def agent_error(self, index: int, message: str) -> None:
        self.cells[index - 1].set_meltdown()
        self.orchestrator_step(f"Agent {index}: {message}", ok=False)

    # -- usage (#2 token/cost) ------------------------------------------------
    def add_usage(self, tokens: int, cost: float) -> None:
        status = self._status()
        status.tokens += int(tokens)
        status.cost += float(cost)

    # -- final report ---------------------------------------------------------
    def set_report(self, markdown: str) -> None:
        self.app.query_one(FinalReportPanel).set_report(markdown)
        self._status().mode = "DONE"


class ResearchApp(App):
    """The TUI application."""

    CSS_PATH = "style.tcss"
    TITLE = "Multi-Agent Research Pipeline"

    BINDINGS = [
        Binding("n", "new_task", "New task"),
        Binding("e", "export", "Export report"),
        Binding("m", "manage_keys", "Keys/model"),
        Binding("q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        # Panels fill the grid cells in this document order. See #main in the .tcss.
        with Container(id="main"):
            yield TaskPanel(id="task")
            yield OrchestratorLog(id="orchestrator")
            yield AgentsPanel(id="agents")
            yield FinalReportPanel(id="report")
        # Footer docks the bottom edge (its default). StatusBar is a normal
        # flow row, so it lands just above the footer (#1 key hints).
        yield StatusBar(id="status-bar")
        yield Footer()

    def on_mount(self) -> None:
        self.theme = "nord"
        self.query_one(StatusBar).mode = "IDLE"
        self._apply_responsive(self.size.width)  # correct layout from the start
        # Splash first; once it dismisses, make sure we have an API key, then
        # sit idle until the user presses `n` to start a research task.
        self.push_screen(SplashScreen(), lambda _result=None: self._startup())

    # -- startup / configuration ----------------------------------------------
    @work(exclusive=True)
    async def _startup(self) -> None:
        if await self._ensure_config():
            self._mark_ready()

    def _mark_ready(self) -> None:
        self.query_one(StatusBar).mode = "READY"
        self.query_one(FinalReportPanel).set_report(READY_HINT)
        self.query_one(OrchestratorLog).add_step(f"Ready — model: {agent.get_model()}")

    async def _ensure_config(self) -> bool:
        """Guarantee a configured client, running the setup flow if needed."""
        if agent is None:
            self.query_one(OrchestratorLog).add_step(
                f"Pipeline unavailable: {_AGENT_IMPORT_ERROR}", ok=False
            )
            self.query_one(StatusBar).mode = "ERROR"
            return False
        agent.migrate_env_if_needed()  # carry over any legacy .env single-config
        if agent.is_configured():
            agent.ensure_client()
            return True
        return await self._run_setup()

    async def _run_setup(self) -> bool:
        """Provider -> key -> fetch models -> pick model. Adds a credential
        profile (auto-labeled) and makes it active."""
        status = self.query_one(StatusBar)

        provider = await self.push_screen_wait(ProviderModal())
        if not provider:
            return False
        base_url = dict(PROVIDERS)[provider]
        if base_url == "__custom__":
            provider = "Custom"
            base_url = (await self.push_screen_wait(
                PromptModal("Enter the API base URL:", "https://…"))).strip()
            if not base_url:
                return False

        key = (await self.push_screen_wait(ApiKeyModal())).strip()
        if not key:
            status.flash("No API key entered.", "error")
            return False

        status.flash("Fetching available models…", "info", timeout=60)
        try:
            models = await agent.list_models(key, base_url)
        except Exception as exc:
            log.exception("list_models failed for base_url=%s", base_url)
            status.flash(f"Couldn't list models: {exc}", "error")
            return False
        if not models:
            status.flash("No models returned for this provider/key.", "error")
            return False

        model = await self.push_screen_wait(ModelPickerModal(models))
        if not model:
            return False

        prof = agent.add_profile(provider, base_url, key, model)  # saves + activates
        log.info("added profile | %s | base_url=%s | model=%s", prof["label"], base_url, model)
        status.flash(f"✓ Added {prof['label']}: {model}", "success")
        return True

    # -- actions --------------------------------------------------------------
    def action_new_task(self) -> None:
        self.prompt_and_run()

    def action_manage_keys(self) -> None:
        self._manage_keys()

    @work(exclusive=True)
    async def _manage_keys(self) -> None:
        """`m`: pick the active key (only meaningful with >1) or add a new one."""
        if agent is None:
            return
        agent.migrate_env_if_needed()
        profiles = agent.list_profiles()
        if not profiles:                       # nothing saved yet -> first setup
            if await self._run_setup():
                self._mark_ready()
            return
        choice = await self.push_screen_wait(KeysModal(profiles, agent.active_id()))
        if not choice:
            return
        if choice == KeysModal.ADD:
            if await self._run_setup():
                self._mark_ready()
        else:
            agent.set_active(choice)
            self.query_one(StatusBar).flash(
                f"Active: {agent.get_active_profile()['label']}", "success")
            self._mark_ready()

    def on_key(self) -> None:
        # Any keypress clears a lingering status-bar toast.
        self.query_one(StatusBar).clear_message()

    def on_resize(self, event) -> None:
        # #7 responsive: collapse the grid to a single column on narrow terminals.
        self._apply_responsive(event.size.width)

    def _apply_responsive(self, width: int) -> None:
        try:
            self.query_one("#main").set_class(width < 90, "-narrow")
        except Exception:
            pass  # #main not composed yet

    def on_agent_cell_selected(self, message: AgentCell.Selected) -> None:
        # #5 drill-down: open the detail modal for the clicked/activated cell.
        self.push_screen(AgentDetailModal(message.cell))

    # ========================================================================
    # EXPORT
    #
    # `e` is ignored (with a hint) unless a completed report exists. The picker
    # + file write run in a worker so push_screen_wait has an active worker and
    # the UI never blocks on disk I/O.
    # ========================================================================
    def action_export(self) -> None:
        status = self.query_one(StatusBar)
        if status.mode != "DONE" or not self.query_one(FinalReportPanel).get_markdown().strip():
            status.flash("Nothing to export yet — finish a run first.")
            return
        self._export_flow()

    @work(exclusive=True)
    async def _export_flow(self) -> None:
        fmt = await self.push_screen_wait(ExportModal())
        if not fmt:
            return  # cancelled
        status = self.query_one(StatusBar)
        task = self.query_one(TaskPanel).query or "report"
        markdown = self.query_one(FinalReportPanel).get_markdown()
        try:
            path = export.export_report(markdown, task, fmt)
            log.info("export ok | fmt=%s | path=%s", fmt, path)
            status.flash(f"✓ Saved to {export.friendly_path(path)}", "success")
        except Exception as exc:  # bad perms, disk full, render error — don't crash
            log.exception("export failed | fmt=%s", fmt)
            status.flash(f"✗ Export failed: {exc}", "error")

    # ========================================================================
    # REAL PIPELINE
    #
    # A Textual worker (@work) => runs on the app's event loop. It prompts for a
    # task via the modal, then hands off to agent.run_pipeline with a
    # TuiReporter. All widget updates flow back through that reporter.
    # ========================================================================
    @work(exclusive=True)
    async def prompt_and_run(self) -> None:
        if not await self._ensure_config():
            return
        task = await self.push_screen_wait(PromptModal("Enter your research task:"))
        if not task or not task.strip():
            return  # cancelled — leave whatever is on screen

        status = self.query_one(StatusBar)
        status.mode, status.meltdowns, status.tokens, status.cost = "ORCHESTRATING", 0, 0, 0.0
        self.query_one(OrchestratorLog).clear_log()
        self.query_one(FinalReportPanel).set_report("*Running pipeline…*")
        self.query_one(AgentsPanel).populate([])  # clear any previous run

        reporter = TuiReporter(self)
        log.info("pipeline start | model=%s | task=%r", agent.get_model(), task.strip())
        try:
            # >>> This is the single hook into your code. Same call you'd make
            #     from a CLI, but with a UI reporter instead of the console one.
            await agent.run_pipeline(task.strip(), reporter)
            log.info("pipeline done | mode=%s", status.mode)
        except Exception as exc:  # surface pipeline errors instead of crashing the UI
            log.exception("pipeline failed")  # full traceback + error body to the log
            self.query_one(OrchestratorLog).add_step(f"Pipeline error: {exc}", ok=False)
            self.query_one(OrchestratorLog).add_step("(full details in logs/prism.log)", ok=False)
            status.mode = "ERROR"


def main() -> None:
    log.info("app start")
    ResearchApp().run()
    log.info("app exit")


if __name__ == "__main__":
    main()

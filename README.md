<div align="center">

# PRISM

**A lean, terminal-native multi-agent research tool.**

One query in → an orchestrator splits it, subagents research in parallel, and a
single merged report comes out — all inside a keyboard-driven TUI.

![PRISM splash](assets/splash.png)

</div>

---

## What it is

PRISM is a small, focused research agent that runs entirely in your terminal. It
takes a question, decides whether it's clear enough to answer, breaks it into the
minimum set of parallel research subtasks, runs each as a web-searching subagent
(each guarded by [Sotis](https://github.com/Shaurya-34/Sotis) against runaway
"meltdowns"), and synthesizes the results into one markdown report you can read and
export — without ever leaving the terminal.

The design goal is **minimalism**: the entire agent brain lives in a single file,
the UI is a thin layer on top, and it talks to *any* OpenAI-compatible provider.

> The orchestrator + subagent architecture is inspired by
> [Claude's multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system).
> Long-term subagent reliability is handled by **[Sotis](https://github.com/Shaurya-34/Sotis)**,
> my own agent-reliability library that detects and halts runaway agent loops/meltdowns.

### Lean by design

- 🧠 **Core logic in one file.** The whole pipeline — ambiguity check, task
  decomposition, parallel subagents, Sotis meltdown-guarding, and the final
  merge — lives in **`agent.py`**. It runs standalone (`python agent.py`) with no
  UI at all. Everything else is presentation.
- 🖥️ **Terminal-native.** Built on [Textual](https://textual.textualize.io/). No
  browser, no Electron, no server — just a fast, keyboard-driven TUI.
- 🔌 **Provider-agnostic.** Works with any OpenAI-compatible endpoint (OpenAI,
  OpenRouter, Groq, Together, DeepSeek, Mistral, local models, …). Bring your key.
- 🪶 **Few dependencies, no system libraries.** PDF export uses pure-Python
  `fpdf2`, so it containerizes cleanly (no Cairo/Pango headaches).

---

## Features

**Multi-agent pipeline.** The orchestrator splits a comparison like *"iPhone 16 vs
Galaxy S25"* into one focused subtask per entity, then runs them concurrently
(`asyncio.gather`). Live status glyphs, per-agent timers, and a `done/total`
counter show the fan-out as it happens.

![Parallel subagents](assets/run-agents.png)

**Drill into any agent.** Click a cell (or press Enter) to see that subagent's full
subtask and result.

![Agent detail](assets/agent-detail.png)

**Bring any key, pick any model.** On first run a short setup flow — **Provider →
API key → Model** — configures you. The model list is fetched live from your
provider and is searchable.

<table>
<tr>
<td><img src="assets/setup-provider.png" alt="Provider picker"></td>
<td><img src="assets/setup-model.png" alt="Model picker (searchable)"></td>
</tr>
</table>

**Multiple keys.** Save several keys (even two for the same provider, auto-labeled
"Groq 1", "Groq 2"), and switch the active one with `m`. The picker only appears
when you have more than one.

**Export anywhere.** Save the final report as **Markdown**, **Plain Text**, or
**PDF** to `~/agent-reports/`.

![Export](assets/export.png)

**Other niceties:** ambiguity clarification via modal (no blocking prompts),
meltdown detection with a live count, a running token/cost estimate, a Nord theme,
a responsive layout, and rotating file logs at `logs/prism.log`.

---

## Quick start

```bash
pip install -r requirements.txt
python app.py
```

On first launch, pick a provider, paste your key, and choose a model. Then:

| Key | Action |
|-----|--------|
| `n` | New research task |
| `e` | Export the report (Markdown / Text / PDF) |
| `m` | Manage keys / switch model |
| `q` | Quit |

Run the pipeline headless (no UI) with `python agent.py`.

Requires **Python 3.12+** and an API key for any OpenAI-compatible provider.

---

## Docker

Fully containerized — and because `fpdf2` is pure-Python, the image needs **no
system libraries**.

```powershell
# build
docker build -t prism .

# run (interactive terminal + colour + your key + a reports volume)
docker run -it --rm -e COLORTERM=truecolor -e TERM=xterm-256color \
  --env-file .env -v ${PWD}\reports:/app/reports prism
```

- **`-it`** is required — it's a TUI and needs a terminal.
- **`--env-file .env`** injects your key at runtime (`LLM_API_KEY` / `LLM_BASE_URL`
  / `LLM_MODEL`); secrets are **never** baked into the image (`.dockerignore`
  excludes `.env` and `credentials.json`).
- **`COLORTERM=truecolor`** makes the Nord theme render in full colour.
- Exported reports land in your host `reports/` via the volume mount.

---

## Configuration

Keys are stored as credential **profiles** (provider + base URL + key + model) in a
gitignored `credentials.json`; a legacy `.env` single-config
(`LLM_API_KEY` / `LLM_BASE_URL` / `LLM_MODEL`) is migrated on first run. Nothing is
logged or committed.

Cost estimates use two constants at the top of `agent.py`
(`INPUT_COST_PER_1M` / `OUTPUT_COST_PER_1M`, overridable via env) — set them to your
provider's real rates if you want the status-bar `$` figure to be accurate.

---

## Tests

Headless tests (no network, no API key) cover the pipeline↔UI wiring, the setup
and multi-key flows, and export. Run them from the repo root as modules:

```bash
python -m tests.smoke_test
python -m tests.test_setup
python -m tests.test_bridge
python -m tests.test_export
python -m tests.test_frontend
python -m tests.test_usage
python -m tests.test_subagent_guard
```

---

## Project layout

| File | Purpose |
|------|---------|
| **`agent.py`** | **The entire agent core** — orchestrator, subagents, merge, provider config. |
| `app.py` | Textual app, modals, and the reporter that drives the widgets. |
| `widgets.py` | Panels, agent cells, and the status bar. |
| `splash.py` · `export.py` · `logsetup.py` | Splash screen · report export · logging. |
| `style.tcss` | Textual (CSS) styling. |
| `tests/` | Headless tests (run as `python -m tests.<name>`). |

---

## License

MIT — see [LICENSE](LICENSE).

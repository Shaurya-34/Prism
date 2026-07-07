"""Startup splash screen — renders the app title with pyfiglet in Nord colours.

Shows the PRISM logo (a space between each letter) with animated loading dots
(P R I S M . -> P R I S M .. -> P R I S M ...), holds a few seconds, then
dismisses to reveal the main UI. Dismisses early on any keypress.

To "fit the frame", the largest font whose rendered width fits the terminal is
chosen at mount time — alligator when there's room, a more compact block font
otherwise.
"""

from __future__ import annotations

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import Static

TITLE = "PRISM"
# Always use alligator (kept as a list so the mount logic is unchanged).
FONTS = ["alligator"]
DURATION = 3.5          # seconds on screen
DOT_INTERVAL = 0.45     # seconds between dot frames
DOT_COUNTS = (1, 2, 3)  # cycles PRISM . -> PRISM .. -> PRISM ...
LOGO_COLOR = "#88C0D0"  # Nord "frost" — blue
H_MARGIN = 18           # leave room for #splash-box padding + a small buffer


def _build_frames(font: str) -> tuple[list[str], int]:
    """Render PRISM (letters spaced, a space before the dots) with 1..3 dots.
    Frames are padded to a common width so letters stay fixed and dots grow."""
    spaced = " ".join(TITLE)  # "P R I S M"
    try:
        from pyfiglet import Figlet
        fig = Figlet(font=font, width=300)  # wide canvas so nothing wraps
        raw = [fig.renderText(spaced + " " + "." * n).rstrip("\n") for n in DOT_COUNTS]
    except Exception:
        raw = [spaced + " " + "." * n for n in DOT_COUNTS]

    width = max(len(line) for art in raw for line in art.splitlines())
    frames = ["\n".join(line.ljust(width) for line in art.splitlines()) for art in raw]
    return frames, width


_FRAME_CACHE: dict[str, tuple[list[str], int]] = {}


def _frames_for(font: str) -> tuple[list[str], int]:
    if font not in _FRAME_CACHE:
        _FRAME_CACHE[font] = _build_frames(font)
    return _FRAME_CACHE[font]


class SplashScreen(Screen):
    """Full-screen title card with animated loading dots, sized to fit."""

    def compose(self) -> ComposeResult:
        with Vertical(id="splash-box"):
            yield Static(id="splash-title")

    def on_mount(self) -> None:
        self._done = False
        self._i = 0

        # Pick the largest font that fits the current terminal width.
        avail = self.app.size.width - H_MARGIN
        self._frames, _ = _frames_for(FONTS[-1])  # smallest as fallback
        for font in FONTS:
            frames, width = _frames_for(font)
            if width <= avail:
                self._frames = frames
                break

        self._title = self.query_one("#splash-title", Static)
        self._render_frame()
        self._ticker = self.set_interval(DOT_INTERVAL, self._advance)
        self.set_timer(DURATION, self._finish)

    def _render_frame(self) -> None:
        self._title.update(Text(self._frames[self._i % len(self._frames)], style=LOGO_COLOR))

    def _advance(self) -> None:
        self._i += 1
        self._render_frame()

    def on_key(self) -> None:
        self._finish()  # let the user skip the splash

    def _finish(self) -> None:
        if self._done:
            return
        self._done = True
        self._ticker.stop()
        self.dismiss()

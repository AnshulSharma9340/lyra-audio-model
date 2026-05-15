"""Single source of truth for the model's name, version, and ASCII banner.

Everything user-facing (CLI banners, log lines, ONNX metadata, model
__repr__) should import from here so the brand stays consistent.
"""
from __future__ import annotations

import os
import shutil

NAME      = "Lyra-Audio"
FAMILY    = "Lyra"
VERSION   = "0.1.0"
TAGLINE   = "Real-Time Speech Enhancement Engine"
HOMEPAGE  = "https://github.com/anshu/audio-llm"
LICENSE   = "Apache-2.0"

# 5-row figlet block letters for "LYRA".
_LOGO = r"""
 ██      ██    ██ ██████   █████
 ██       ██  ██  ██   ██ ██   ██
 ██        ████   ██████  ███████
 ██         ██    ██   ██ ██   ██
 ███████    ██    ██   ██ ██   ██
""".strip("\n")


def banner(extra: str | None = None) -> str:
    """Return the full ASCII banner ready to print."""
    width = max(shutil.get_terminal_size((80, 20)).columns, 64)
    width = min(width, 100)
    bar = "═" * (width - 2)
    sub = f"{NAME} v{VERSION} | {TAGLINE}"
    out: list[str] = [
        f"╔{bar}╗",
        f"║{' ' * (width - 2)}║",
    ]
    for line in _LOGO.splitlines():
        out.append("║ " + line.ljust(width - 4) + " ║")
    out.append(f"║{' ' * (width - 2)}║")
    out.append("║ " + sub.ljust(width - 4) + " ║")
    if extra:
        out.append("║ " + extra.ljust(width - 4) + " ║")
    out.append(f"║{' ' * (width - 2)}║")
    out.append(f"╚{bar}╝")
    return "\n".join(out)


def print_banner(extra: str | None = None) -> None:
    """Print the banner to stdout, honouring NO_COLOR / TERM=dumb."""
    text = banner(extra)
    if os.environ.get("NO_COLOR") or os.environ.get("TERM") == "dumb":
        print(text)
        return
    print(f"\033[1;36m{text}\033[0m")


def short_id() -> str:
    """One-liner id for log headers."""
    return f"{NAME} v{VERSION}"


__all__ = [
    "NAME", "FAMILY", "VERSION", "TAGLINE", "HOMEPAGE", "LICENSE",
    "banner", "print_banner", "short_id",
]

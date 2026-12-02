"""Render the task-design figure from three deterministic expert replays.

Run with the package installed and optional plotting dependencies:
    python -m pip install matplotlib pillow
    python examples/plot_task_design.py
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from random import Random

from egg_tir.environments import FaultEpisode, ToolResult, make_environment
from matplotlib import get_data_path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SEED = 17
SIZE = 1740, 1036
FONTS = Path(get_data_path()) / "fonts" / "ttf"
PAPER = "#F8F5ED"
INK = "#24241F"
SUBTLE = "#666155"
RULE = "#D8D1C4"
CARD = "#FDFBF5"
TEAL = "#24564D"
TEAL_PAPER = "#E4EEE7"
CLAY = "#9B4932"
CLAY_PAPER = "#F5E4DB"


@dataclass(frozen=True)
class Tile:
    label: str
    action: str
    observation: str = ""
    tone: str = "plain"


def replay(
    name: str, *, fault: bool = False, **options: object
) -> tuple[str, str, list[tuple[str, ToolResult]]]:
    environment = make_environment(name, **options)
    task = environment.sample(Random(SEED))
    episode = environment.start(task, SEED)
    if fault:
        episode = FaultEpisode(episode, SEED, first_status="TOUT")
    calls = []
    for kind, value in environment.expert(task, "retry" if fault else "tools"):
        if kind == "call":
            calls.append((value, episode.call(value)))
        elif kind == "answer" and episode.finish(value).success:
            return task.prompt, value, calls
    raise ValueError(f"Unable to replay the {name} fixture")


def call_tile(action: str, result: ToolResult, tone: str = "plain") -> Tile:
    observation = result.text if result.status == "OK" else result.status
    return Tile("CALL", action, observation, tone)


def fixtures() -> list[tuple[str, tuple[str, str], str, list[Tile]]]:
    prompt, reverse_answer, reverse = replay("reverse", tiers=["chain"])
    _, search_answer, search = replay("search", top_k=1)
    _, transaction_answer, transaction = replay("stateful", fault=True)
    return [
        (
            "Reversal",
            ("The next span starts at", "an observed index."),
            reverse_answer,
            [
                Tile("PROMPT", prompt.split()[0]),
                call_tile(*reverse[0]),
                call_tile(*reverse[1], tone="evidence"),
                call_tile(*reverse[2]),
            ],
        ),
        (
            "Retrieval",
            ("The index supplies", "the next query."),
            search_answer,
            [
                call_tile(*search[0]),
                call_tile(*search[1], tone="evidence"),
                call_tile(*search[2]),
                call_tile(*search[3]),
            ],
        ),
        (
            "Transaction",
            ("A timeout happens", "before mutation."),
            transaction_answer,
            [
                call_tile(*transaction[0], tone="fault"),
                call_tile(*transaction[1], tone="evidence"),
                call_tile(*transaction[2]),
                call_tile(*transaction[3]),
            ],
        ),
    ]


def plot(output: Path) -> None:
    figure = Image.new("RGB", SIZE, PAPER)
    draw = ImageDraw.Draw(figure)

    def font(name: str, size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(str(FONTS / name), size)

    display = font("STIXGeneral.ttf", 75)
    row_title = font("STIXGeneral.ttf", 56)
    subtitle = font("DejaVuSans.ttf", 29)
    body = font("DejaVuSans.ttf", 27)
    label = font("DejaVuSans-Bold.ttf", 21)
    mono = font("DejaVuSansMono.ttf", 25)
    mono_label = font("DejaVuSansMono.ttf", 21)
    footer = font("DejaVuSans.ttf", 23)

    def text(x: int, y: int, value: str, face: ImageFont.FreeTypeFont, color: str = INK) -> None:
        draw.text((x, y), value, font=face, fill=color, anchor="lt")

    def tile(x: int, y: int, step: Tile) -> None:
        fill, accent = {
            "plain": (CARD, SUBTLE),
            "evidence": (TEAL_PAPER, TEAL),
            "fault": (CLAY_PAPER, CLAY),
        }[step.tone]
        draw.rounded_rectangle((x, y, x + 270, y + 158), radius=14, fill=fill, outline=RULE, width=2)
        text(x + 20, y + 17, step.label, label, accent)
        text(x + 20, y + 48, step.action, mono)
        if step.observation:
            draw.line((x + 20, y + 86, x + 250, y + 86), fill=RULE, width=2)
            text(x + 20, y + 99, "OBS", label, accent)
            text(x + 20, y + 126, step.observation, mono_label, accent)

    text(73, 59, "BENCHMARK DESIGN", label, CLAY)
    text(69, 103, "The next action starts with evidence.", display)
    text(74, 195, "Three seeded episodes from one tool-using runtime.", subtitle, SUBTLE)
    text(73, 268, "WORLD", label, SUBTLE)
    text(433, 268, "ACTIONS AND RUNTIME OBSERVATIONS", label, SUBTLE)
    draw.line((73, 306, 1667, 306), fill=RULE, width=2)

    for y, (name, details, answer, steps) in zip((328, 540, 752), fixtures()):
        draw.line((73, y + 3, 73, y + 160), fill=TEAL, width=5)
        text(95, y + 9, name, row_title)
        for offset, line in enumerate(details):
            text(98, y + 71 + offset * 33, line, body, SUBTLE)
        text(98, y + 142, "ANS", label, TEAL)
        text(154, y + 142, answer, mono_label, TEAL)
        for column, step in enumerate(steps):
            x = 433 + 314 * column
            tile(x, y, step)
            if column < len(steps) - 1:
                arrow_x, arrow_y = x + 280, y + 76
                draw.line((arrow_x, arrow_y, arrow_x + 22, arrow_y), fill=SUBTLE, width=2)
                draw.line(
                    (arrow_x + 15, arrow_y - 7, arrow_x + 22, arrow_y, arrow_x + 15, arrow_y + 7),
                    fill=SUBTLE, width=2,
                )
        draw.line((73, y + 184, 1667, y + 184), fill=RULE, width=2)

    text(74, 965, f"Public expert replay  •  seed {SEED}", footer, SUBTLE)
    draw.text(
        (1667, 965), "All three episodes pass exact verification",
        font=footer, fill=TEAL, anchor="rt",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.save(output, lossless=True, method=6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs" / "assets" / "task-design.webp")
    plot(parser.parse_args().output)

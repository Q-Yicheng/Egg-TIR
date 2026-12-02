"""Render a successful chain reversal from an ``egg-tir eval --trace`` JSON file."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

from egg_tir.protocol import COMPACT_VOCAB_SIZE, Protocol, Token


PAPER = "#F8F3EA"
INK = "#242A27"
SOFT = "#555852"
RULE = "#D4C9B9"
PALE = "#FCF9F3"
RUST = "#8E402C"
TEAL = "#285E56"
COLORS = {
    "prompt": ("#F0E8DA", "#D8C9B5", SOFT),
    "call": ("#F5DDD1", "#CB8D73", RUST),
    "obs": ("#E0EDE7", "#92B9AC", TEAL),
    "answer": ("#F5DDD1", "#CB8D73", RUST),
}
FRAMES = {
    Token.CALL: ("call", Token.CALL_END),
    Token.OBS: ("obs", Token.OBS_END),
    Token.ANS: ("answer", Token.ANS_END),
}


@dataclass(frozen=True)
class Span:
    kind: str
    text: str
    tokens: int

    @property
    def action(self) -> bool:
        return self.kind in {"call", "answer"}


def read_spans(row: dict, protocol: Protocol) -> list[Span]:
    ids, mask = row["token_ids"], row["policy_mask"]
    if not ids or ids[0] != Token.BOS or len(ids) != len(mask):
        raise ValueError("Trace must have a BOS and one mask value per token")
    first_action = mask.index(True)
    prompt = protocol.vocabulary.decode_payload(ids[1:first_action])
    spans = [Span("prompt", prompt, first_action)]
    index = first_action
    while index < len(ids):
        if ids[index] not in FRAMES:
            raise ValueError("Choose a trajectory made of tool calls, observations, and a final answer")
        kind, closing = FRAMES[ids[index]]
        end = ids.index(closing, index + 1) + 1
        span = Span(kind, protocol.vocabulary.decode_payload(ids[index + 1:end - 1]), end - index)
        if any(item != span.action for item in mask[index:end]):
            raise ValueError("Trace mask disagrees with its protocol spans")
        spans.append(span)
        index = end
    expected = ["prompt", "call", "obs", "call", "obs", "call", "obs", "answer"]
    if [span.kind for span in spans] != expected:
        raise ValueError("Choose a successful chain with three call/observation pairs")
    if spans[-1].text != row["answer"]:
        raise ValueError("Trace answer metadata disagrees with its answer span")
    actions = sum(span.tokens for span in spans if span.action)
    if actions != row["generated_tokens"] or len(ids) - actions != row["input_read_tokens"]:
        raise ValueError("Trace token counts disagree with its mask")
    return spans


def render(row: dict, spans: list[Span], output: Path, source_label: str) -> None:
    fig = plt.figure(figsize=(12, 7.3), facecolor=PAPER)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1), frameon=False)
    ax.set_axis_off()
    left, right = 0.053, 0.947

    def text(x, y, label, *, size=14, color=INK, weight="normal", align="left", mono=False):
        ax.text(x, y, label, fontsize=size, color=color, weight=weight, va="center", ha=align,
                family="DejaVu Sans Mono" if mono else "DejaVu Sans")

    def card(x, y, width, height, fill, edge=RULE):
        box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.002,rounding_size=0.009",
                             facecolor=fill, edgecolor=edge, linewidth=0.85)
        ax.add_patch(box)

    def arrow(start, end, y):
        ax.annotate("", xy=(end, y), xytext=(start, y),
                    arrowprops={"arrowstyle": "-|>", "color": SOFT, "lw": 1.25, "mutation_scale": 14})

    text(left, 0.948, "EGG-TIR  /  TRACE WALKTHROUGH", size=11.8, mono=True, color=RUST, weight="bold")
    text(left, 0.882, "One trajectory, two views", size=39, weight="bold")
    split = {"dev": "Development", "test": "Test"}.get(row.get("split"), "Evaluation")
    text(left, 0.822, f"Chain reversal from the {source_label}  ·  {split} split", size=15, color=SOFT)
    card(0.797, 0.819, 0.15, 0.114, "#E5EEE8", "#B1C8BE")
    text(0.872, 0.890, f'{row["reward"]:.2f}', size=33, color=TEAL, weight="bold", align="center")
    text(0.872, 0.842, "Reward · exact match", size=9.6, color=TEAL, weight="bold", align="center")
    ax.plot([left, right], [0.782, 0.782], color=RULE, linewidth=1)

    text(left, 0.742, "01  /  RECORDED INTERACTION", size=12, mono=True, weight="bold")
    text(right, 0.742, f'{row["tool_calls"]} tool calls  ·  {row["status_counts"].get("OK", 0)} OK',
         size=13, color=TEAL, align="right")
    labels = ("PROMPT", "CALL 1", "OBS 1", "CALL 2", "OBS 2", "CALL 3", "OBS 3", "ANSWER")
    gap = 0.009
    width = (right - left - gap * (len(spans) - 1)) / len(spans)
    for index, (span, label) in enumerate(zip(spans, labels)):
        x = left + (width + gap) * index
        fill, _, accent = COLORS[span.kind]
        card(x, 0.561, width, 0.128, fill)
        center = x + width / 2
        text(center, 0.661, label, size=9.7, weight="bold", color=accent, align="center", mono=True)
        payload = span.text.split()[0] if span.kind == "prompt" else span.text
        text(center, 0.620, payload, size=12.5, weight="bold", align="center", mono=True)
        text(center, 0.582, f"{span.tokens} tokens", size=10.3, color=SOFT, align="center")
    text(left, 0.521, "Each observation enters the context before the next model action.", size=13.7, color=SOFT)
    ax.plot([left, right], [0.477, 0.477], color=RULE, linewidth=1)

    total = sum(span.tokens for span in spans)
    text(left, 0.438, "02  /  TRAINING VIEW", size=12, mono=True, weight="bold")
    text(right, 0.438, f'{row["generated_tokens"]} action tokens  ·  {row["input_read_tokens"]} context tokens',
         size=13, color=SOFT, align="right")
    rail_left = 0.218
    text(left, 0.368, "Replay history", size=13, weight="bold")
    text(left, 0.312, "policy_mask", size=12.7, weight="bold", mono=True)
    cursor = rail_left
    for span, label in zip(spans, labels):
        fill, strip, accent = COLORS[span.kind]
        width = span.tokens / total * (right - rail_left)
        ax.add_patch(Rectangle((cursor, 0.348), width, 0.040, facecolor=strip, edgecolor=PAPER, linewidth=1.2))
        ax.add_patch(Rectangle((cursor, 0.292), width, 0.040, facecolor=fill, edgecolor=PAPER, linewidth=1.2))
        center = cursor + width / 2
        text(center, 0.368, label.split()[0], size=9.1, color=INK, weight="bold", align="center", mono=True)
        text(center, 0.312, "1" if span.action else "0", size=13, color=accent, weight="bold", align="center", mono=True)
        cursor += width
    text(left, 0.258, f"Replay reads all {total} tokens and scores each action from its preceding prefix.",
         size=12.4, color=SOFT)

    flow = (
        ("Episode reward", f'{row["reward"]:.2f}  ·  exact match'),
        ("Advantage estimator", "Group baseline or critic"),
        ("Masked policy loss", "Log-probs at model actions"),
    )
    flow_gap = 0.050
    box_width = (right - left - 2 * flow_gap) / 3
    for index, (label, body) in enumerate(flow):
        x = left + (box_width + flow_gap) * index
        card(x, 0.114, box_width, 0.093, PALE)
        text(x + 0.015, 0.174, label, size=14, color=RUST if index == 2 else INK, weight="bold")
        text(x + 0.015, 0.137, body, size=11.6, color=SOFT)
        if index < len(flow) - 1:
            arrow(x + box_width + 0.005, x + box_width + flow_gap - 0.005, 0.161)

    ax.plot([left, right], [0.079, 0.079], color=RULE, linewidth=0.8)
    text(left, 0.046, f'CASE  {row["task_id"][:12]}', size=10.5, color=SOFT, mono=True)
    text(right, 0.046, "The training view illustrates the update path for this trace format.",
         size=10.7, color=SOFT, align="right")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, pil_kwargs={"lossless": True, "method": 6})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="path to a clean reversal development trace")
    parser.add_argument("--output", type=Path, default=Path("docs/assets/trajectory-to-update.webp"))
    parser.add_argument("--task-id", help="choose a specific successful chain case")
    parser.add_argument("--vocab-size", type=int, default=COMPACT_VOCAB_SIZE)
    parser.add_argument("--source-label", default="frozen SFT pilot")
    args = parser.parse_args()

    protocol = Protocol.for_vocab_size(args.vocab_size)
    for row in json.loads(args.trace.read_text(encoding="utf-8")):
        if not row["success"] or row.get("stratum") != "chain":
            continue
        if args.task_id is not None and row["task_id"] != args.task_id:
            continue
        try:
            spans = read_spans(row, protocol)
        except ValueError:
            if args.task_id is not None:
                raise
            continue
        render(row, spans, args.output, args.source_label)
        return
    parser.error("trace has no matching successful three-call chain case")


if __name__ == "__main__":
    main()

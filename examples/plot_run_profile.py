"""Plot measured training timing and memory from egg-tir JSONL logs.

Requires Matplotlib and Pillow. Run from a checkout with the cited experiment
logs, or pass the paths to your own runs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter


PAPER = "#fbf7ef"
INK = "#262721"
MUTED = "#66635a"
GRID = "#e5dbcd"
GENERATION = "#b85237"
LEARNER = "#46554c"
OTHER = "#cabeaa"
RESERVED = "#806a57"
GIB = 2**30


@dataclass(frozen=True)
class Profile:
    name: str
    parameters: int
    trajectories: int
    steps: int
    overall: float
    generation: float
    learner: float
    cache_gib: float
    allocated_gib: float
    reserved_gib: float

    @property
    def remainder(self) -> float:
        return self.overall - self.generation - self.learner

    @property
    def workload(self) -> str:
        parameters = (
            f"{self.parameters / 1e6:.1f}M" if self.parameters >= 1_000_000
            else f"{self.parameters / 1e3:.0f}k"
        )
        return f"{parameters} params · {self.trajectories} rollouts/step · {self.steps} {'step' if self.steps == 1 else 'steps'}"


def read_profile(path: Path, name: str) -> Profile:
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = [row for row in records if row["phase"] == "train" and "step" in row]
    parameters = next((row["parameters"] for row in reversed(records) if "parameters" in row), None)
    if not rows or parameters is None:
        raise ValueError(f"Expected per-step measurements and a parameter count in {path}")
    trajectories = {row["episodes"] for row in rows}
    if len(trajectories) != 1:
        raise ValueError(f"Rollout count per step changed in {path}")
    profile = Profile(
        name=name,
        parameters=parameters,
        trajectories=trajectories.pop(),
        steps=len(rows),
        overall=fmean(row["step_seconds"] for row in rows),
        generation=fmean(row["generation_seconds"] for row in rows),
        learner=fmean(row["learner_seconds"] for row in rows),
        cache_gib=max(row["peak_cache_bytes"] for row in rows) / GIB,
        allocated_gib=max(row["peak_cuda_allocated_bytes"] for row in rows) / GIB,
        reserved_gib=max(row["peak_cuda_reserved_bytes"] for row in rows) / GIB,
    )
    if profile.remainder < 0:
        raise ValueError(f"Component timings exceed measured step time in {path}")
    return profile


def _axes_style(axis, num_rows: int) -> None:
    axis.set_facecolor(PAPER)
    axis.set_ylim(num_rows - 0.35, -0.65)
    axis.set_yticks([])
    axis.tick_params(axis="x", colors=MUTED, labelsize=10, length=0, pad=9)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.spines["bottom"].set_color(GRID)
    axis.grid(axis="x", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.axhline(0.58, color=GRID, linewidth=1, zorder=0)


def plot(profiles: list[Profile], output: Path, device_label: str) -> None:
    fig = plt.figure(figsize=(14.4, 6.35), facecolor=PAPER)
    fig.text(0.048, 0.927, "RUNTIME MEASUREMENTS", color=GENERATION, fontweight="bold", fontsize=11)
    fig.text(0.048, 0.844, "Single-card training profile", color=INK, family="DejaVu Serif", fontsize=35)
    fig.text(
        0.050, 0.785,
        f"{device_label}  /  BF16 rollout logs  /  one preflight step and a matched reversal pilot",
        color=MUTED, fontsize=12,
    )
    fig.add_artist(Line2D([0.05, 0.95], [0.745, 0.745], transform=fig.transFigure, color=GRID, linewidth=1))

    time_axis = fig.add_axes([0.242, 0.232, 0.365, 0.386])
    memory_axis = fig.add_axes([0.666, 0.232, 0.285, 0.386])
    positions = range(len(profiles))
    for axis in (time_axis, memory_axis):
        _axes_style(axis, len(profiles))
    time_axis.set_xlim(0, max(item.overall for item in profiles) * 1.13)
    time_axis.set_xlabel("Seconds per training step", color=MUTED, fontsize=11, labelpad=12)
    memory_axis.set_xscale("log")
    memory_axis.set_xlim(min(item.cache_gib for item in profiles) / 1.36, max(item.reserved_gib for item in profiles) * 1.3)
    memory_axis.set_xlabel("GiB, logarithmic scale", color=MUTED, fontsize=11, labelpad=12)
    memory_axis.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2]))
    memory_axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    memory_axis.xaxis.set_minor_locator(NullLocator())

    fig.text(0.242, 0.687, "Mean wall time", fontsize=15, color=INK, fontweight="bold")
    fig.text(0.666, 0.687, "Peak memory", fontsize=15, color=INK, fontweight="bold")
    colors = (GENERATION, LEARNER, OTHER)
    fields = ("generation", "learner", "remainder")
    time_handles = [Patch(color=color, linewidth=0) for color in colors]
    time_axis.legend(
        time_handles, ("Generation", "Learner", "Other"), loc="lower left", bbox_to_anchor=(-0.018, 1.008),
        ncol=3, frameon=False, fontsize=10, labelcolor=MUTED, handlelength=1.2, columnspacing=1.2,
    )
    memory_handles = [
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=GENERATION, markeredgecolor=GENERATION),
        Line2D([], [], marker="s", linestyle="none", markerfacecolor=INK, markeredgecolor=INK),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor=PAPER, markeredgecolor=RESERVED, markeredgewidth=1.5),
    ]
    memory_axis.legend(
        memory_handles, ("KV cache", "Allocated", "Reserved"), loc="lower left", bbox_to_anchor=(-0.038, 1.008),
        ncol=3, frameon=False, fontsize=10, labelcolor=MUTED, handlelength=1.0, columnspacing=1.1,
    )
    for row, item in zip(positions, profiles):
        time_axis.text(-0.044, row - 0.095, item.name, transform=time_axis.get_yaxis_transform(),
                       ha="right", va="center", fontsize=13.5, fontweight="bold", color=INK)
        time_axis.text(-0.044, row + 0.18, item.workload, transform=time_axis.get_yaxis_transform(),
                       ha="right", va="center", fontsize=9, color=MUTED)
        left = 0.0
        for field, color in zip(fields, colors):
            width = getattr(item, field)
            time_axis.barh(row, width, left=left, height=0.36, color=color, linewidth=0)
            left += width
        time_axis.annotate(f"{item.overall:.2f}", (item.overall, row), xytext=(7, 0), textcoords="offset points",
                           ha="left", va="center", color=INK, fontweight="bold", fontsize=10.5)
        memory_axis.scatter(item.cache_gib, row, s=47, color=GENERATION, zorder=3)
        memory_axis.scatter(item.allocated_gib, row - 0.11, s=36, marker="s", color=INK, zorder=3)
        memory_axis.scatter(item.reserved_gib, row + 0.11, s=55, facecolor=PAPER, edgecolor=RESERVED,
                            linewidth=1.6, zorder=3)
    preflight = profiles[0]
    memory_axis.annotate(
        f"{preflight.reserved_gib:.2f}", (preflight.reserved_gib, 0.11), xytext=(8, 0),
        textcoords="offset points", ha="left", va="center", color=RESERVED, fontweight="bold", fontsize=10,
    )
    fig.add_artist(Line2D([0.05, 0.95], [0.132, 0.132], transform=fig.transFigure, color=GRID, linewidth=1))
    fig.text(
        0.050, 0.091,
        "Generation includes prefill and sampling. Other time includes tool execution, verification and remaining overhead.",
        color=MUTED, fontsize=10.3,
    )
    fig.text(
        0.050, 0.051,
        "Allocated and reserved are PyTorch allocator peaks. Each memory series uses its own recorded maximum across steps.",
        color=MUTED, fontsize=10.3,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=185, pil_kwargs={"quality": 92, "method": 6} if output.suffix.lower() == ".webp" else None)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    runs = root / "runs" / "gpu-expansion"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-log", type=Path, default=runs / "l40s-preflight" / "train.jsonl")
    parser.add_argument("--pilot-root", type=Path, default=runs / "reverse-pilot-final",
                        help="reversal suite directory containing its manifest")
    parser.add_argument("--seed", type=int, default=17, help="training seed to plot")
    parser.add_argument("--output", type=Path, default=root / "docs" / "assets" / "l40s-run-profile.webp")
    parser.add_argument("--device-label", default="NVIDIA L40S")
    args = parser.parse_args()
    seed_root = args.pilot_root / "reverse" / f"seed-{args.seed}"
    profiles = [read_profile(args.preflight_log, "L40S preflight")]
    for arm in ("rloo", "grpo", "ppo"):
        profiles.append(read_profile(seed_root / arm / "train" / "metrics.jsonl", f"Reversal · {arm.upper()}"))
    plot(profiles, args.output, args.device_label)


if __name__ == "__main__":
    main()

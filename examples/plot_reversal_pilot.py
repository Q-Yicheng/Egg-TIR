"""Render paired reversal success rates from an Egg-TIR suite report."""

from __future__ import annotations

import argparse
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image


def plot(report: dict, output: Path) -> None:
    evaluations = report["benchmarks"]["reverse"]["evaluation"]
    profiles = [name for name in ("clean", "transient") if name in evaluations]
    if not profiles:
        raise ValueError("The reversal report must contain a clean or transient evaluation")
    families = ["direct", "span", "chain"]
    pairs = [("baseline", "Frozen SFT"), ("rloo", "RLOO"), ("grpo", "GRPO"), ("ppo", "PPO")]
    configured = evaluations[profiles[0]]["overall"]["arms"]
    arms = [(name, label) for name, label in pairs if name in configured]
    seeds = len(report["training_seeds"])

    paper, ink, secondary = "#fbf7ef", "#26241f", "#5c5a50"
    scale = LinearSegmentedColormap.from_list("egg-tir", (paper, "#c2d7cd", "#215e56"))
    figure, panels = plt.subplots(1, len(profiles), figsize=(11.2, 4.25), dpi=158, squeeze=False)
    figure.patch.set_facecolor(paper)
    figure.subplots_adjust(left=0.16, right=0.94, top=0.71, bottom=0.18, wspace=0.40)
    figure.text(0.065, 0.89, "String reversal under matched evaluation", color=ink, fontsize=19, weight="bold")
    seed_label = "One training seed" if seeds == 1 else f"{seeds} training seeds"
    cases = evaluations[profiles[0]]["overall"]["paired_episodes_per_seed"]
    figure.text(0.066, 0.80, f"{seed_label}  /  {cases} paired cases per seed", color=secondary, fontsize=10)

    profile_titles = {"clean": "Clean calls", "transient": "Transient faults"}
    for panel, profile in zip(panels[0], profiles):
        strata = evaluations[profile]["by_stratum"]
        rates = [[strata[family]["arms"][arm]["success"]["mean"] for family in families] for arm, _ in arms]
        panel.imshow(rates, cmap=scale, vmin=0, vmax=1, aspect="auto")
        panel.set_title(profile_titles[profile], color=ink, loc="left", fontsize=11, weight="bold", pad=12)
        panel.set_xticks(range(len(families)), [item.title() for item in families], fontsize=10)
        panel.set_yticks(range(len(arms)), [label for _, label in arms], fontsize=10)
        panel.tick_params(length=0, pad=8, colors=secondary)
        for spine in panel.spines.values():
            spine.set_edgecolor("#d9cdbb")
        for row in range(len(arms) - 1):
            panel.axhline(row + 0.5, color="#d9cdbb", lw=0.85)
        for column in range(len(families) - 1):
            panel.axvline(column + 0.5, color="#d9cdbb", lw=0.85)
        for row, outcomes in enumerate(rates):
            for column, rate in enumerate(outcomes):
                count = strata[families[column]]["paired_episodes_per_seed"]
                label = f"{round(rate * count)}/{count}" if seeds == 1 else f"{rate:.0%}"
                panel.text(column, row, label, ha="center", va="center", fontsize=12,
                           color=ink if rate < 0.67 else "white", weight="bold")

    footer = "Cells show exact task successes." if seeds == 1 else "Cells show mean exact success across seeds."
    figure.text(0.066, 0.047, f"{footer} Each column is a reversal stratum.", color=secondary, fontsize=9)
    encoded = BytesIO()
    figure.savefig(encoded, format="png", facecolor=paper)
    plt.close(figure)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded.seek(0)
    with Image.open(encoded) as image:
        image.convert("RGB").save(output, format="WEBP", quality=91, method=6)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="suite report.json")
    parser.add_argument("--output", type=Path, default=Path("docs/assets/reversal-pilot.webp"))
    args = parser.parse_args()
    plot(json.loads(args.report.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()

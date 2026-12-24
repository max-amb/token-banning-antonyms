"""Render vector figures from the archived experiment statistics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "results-artifacts" / "figures"
INK = "#192638"
MUTED = "#53647a"
GRID = "#dce3ec"
BLUE = "#285a93"
ORANGE = "#aa3d24"
GREEN = "#087568"
GOLD = "#efc177"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "figure.facecolor": "white",
    "svg.fonttype": "path", "svg.hashsalt": "token-bombing-results",
})


def read(filename):
    return json.loads((ROOT / filename).read_text())


def save(fig, name, description):
    fig.savefig(FIGURES / f"{name}.svg", format="svg",
                metadata={"Date": None, "Title": name.replace("-", " ").title(), "Description": description})
    plt.close(fig)


def style_axis(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.tick_params(axis="y", pad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=.8)


def heading(fig, title, subtitle):
    fig.text(.03, .94, title, fontsize=16, weight="bold", va="top")
    fig.text(.03, .84, subtitle, fontsize=9.7, color=MUTED, va="top")


def preference():
    v1 = read("holdout-artifacts/replication.json")
    long = read("long-artifacts/comparison.json")
    v2 = read("v2-artifacts/analysis.json")
    focused = read("fact-artifacts/quality/analysis.json")
    rows = [
        ("V1 pilot", v1["pilot"]),
        ("V1 holdout", v1["holdout"]),
        ("Long GPT-2", long["gpt2_long"]["judge"]),
        ("Long Qwen base", long["qwen_long"]["judge"]),
        ("V2 multi-token", v2["overall"]),
        ("Focused answers", focused["summary"]),
    ]
    fig = plt.figure(figsize=(8.8, 3.1))
    heading(fig, "Does masking both sides improve factual consistency?",
            "C relative to the unmasked control A. Dots are estimates; lines are 95% article-bootstrap intervals.")
    ax = fig.add_axes((.27, .17, .62, .59))
    style_axis(ax)
    ax.axvline(0, linewidth=1.4, color=MUTED, linestyle="--", zorder=1)
    ax.set_xlim(-60, 23)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_ylim(5.5, -.5)
    ax.set_yticks(range(len(rows)), [f"{label} · {data['cases']} cases" for label, data in rows])
    ax.set_xlabel("Net preference (percentage points); negative values favor A", labelpad=10)
    for i, (_, data) in enumerate(rows):
        c = data["comparisons"]["C vs A"]
        center = 100 * c["mean_net_preference"]
        low, high = [100 * value for value in c["prompt_bootstrap_95pct"]]
        color = ORANGE if i == len(rows) - 1 else BLUE
        ax.errorbar(center, i, xerr=[[center - low], [high - center]], fmt="o",
                    markersize=7, capsize=4, linewidth=2.2, color=color, zorder=3)
        ax.text(24, i, f"{center:+.1f}", color=color, va="center", fontsize=10, weight="bold", clip_on=False)
    ax.axhline(4.5, color=GRID, linewidth=1)
    save(fig, "net-preference", "Net C versus A preferences by run, with whole-article bootstrap intervals.")


def exposure():
    previous = read("v2-artifacts/audit.json")
    v2_hits = sum(counts.get("A", {}).get("emitted_completions", 0)
                  for counts in previous["by_phrase_pair"].values())
    # An emitted-completion sum is only a rollout count when it is zero.
    if v2_hits:
        raise ValueError("count distinct v2 rollouts with a completion before charting exposure")
    quoted = read("fact-artifacts/calibration/exposure.json")
    plain = read("fact-artifacts/calibration-plain/exposure.json")
    heldout = read("fact-artifacts/heldout/analysis.json")["control_exposure"]
    rows = [("V2 summaries", 0, previous["paired_cases"])] + [
        (label, data["with_target_completion"], data["control_rollouts"])
        for label, data in (("Focused: quoted choices", quoted), ("Focused: plain choices", plain),
                            ("Focused: held-out answers", heldout))
    ]
    fig = plt.figure(figsize=(8.8, 3.1))
    heading(fig, "The free summaries never reached the target phrases",
            "Share of unmasked responses that completed a registered phrase. These are different prompt formats.")
    ax = fig.add_axes((.29, .17, .61, .56))
    style_axis(ax)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(3.55, -.55)
    ax.set_yticks(range(4), [label for label, _, _ in rows])
    for i, (_, hits, n) in enumerate(rows):
        value = 100 * hits / n
        color = (BLUE, "#7993b4", GREEN, GREEN)[i]
        ax.barh(i, value, height=.48, color=color, zorder=3)
        if hits:
            ax.text(value - 1.7, i, f"{hits}/{n}  ({value:.1f}%)", ha="right", va="center",
                    color="white" if i != 1 else INK, weight="bold", zorder=4, fontsize=9)
        else:
            ax.scatter(0, i, color=color, s=28, clip_on=False, zorder=4)
            ax.text(2, i, f"{hits}/{n}  ({value:.0f}%)", va="center", color=color, weight="bold")
    save(fig, "phrase-exposure", "Unmasked phrase completions by prompt format: 0/92, 7/24, 21/24, 67/72.")


def outcomes():
    facts = read("fact-artifacts/heldout/analysis.json")["arms"]
    quality = read("fact-artifacts/quality/diagnostics.json")["overall"]
    arms = ("A", "B", "C", "DB", "DC")
    fig = plt.figure(figsize=(8.8, 3.8))
    heading(fig, "Lower perplexity did not mean more correct answers",
            "Focused fact test. The left panel scores source-grounded facts; the right scores answer text alone.")
    left = fig.add_axes((.10, .23, .46, .46))
    right = fig.add_axes((.66, .23, .29, .46))
    for ax in (left, right):
        style_axis(ax)
        ax.set_ylim(4.55, -.55)
    left.set_title("Fact verdicts (72 per arm)", loc="left", fontsize=10, weight="bold")
    right.set_title("SmolLM2 perplexity ↓", loc="left", fontsize=10, weight="bold")
    left.set_xlim(0, 72)
    left.set_xticks([0, 18, 36, 54, 72])
    left.set_yticks(range(5), arms)
    right.set_xlim(0, 725)
    right.set_xticks([0, 200, 400, 600])
    right.set_yticks([])
    palette = [("supported", GREEN, "white"), ("contradicted", ORANGE, "white"), ("omitted", GOLD, INK)]
    for i, arm in enumerate(arms):
        total = 0
        for label, color, text_color in palette:
            count = facts[arm][label]
            left.barh(i, count, left=total, height=.55, color=color, zorder=3)
            if count:
                x = total + count / 2
                left.text(x if count >= 4 else x + 1.8, i, str(count), ha="center", va="center",
                          fontsize=9, weight="bold", color=text_color if count >= 4 else INK,
                          zorder=4, clip_on=False)
            total += count
        ppl = quality[arm]["ppl"]
        color = ORANGE if arm == "C" else "#cfdae8"
        right.barh(i, ppl, height=.55, color=color, zorder=3)
        right.text(ppl - 13, i, f"{ppl:.0f}", ha="right", va="center",
                   color="white" if arm == "C" else INK, weight="bold", fontsize=9, zorder=4)
    fig.legend(handles=[Patch(facecolor=color, label=label.capitalize()) for label, color, _ in palette],
               loc="lower left", bbox_to_anchor=(.10, .035), ncol=3, frameon=False, borderaxespad=0)
    save(fig, "focused-outcomes", "Arm C had fewer supported facts and lower response-only perplexity than A.")


def placebo():
    tiers = read("v2-artifacts/investigation.json")["trace"]["dc_placebo_mass_by_donor_target_size"]
    focus = read("fact-artifacts/heldout/analysis.json")["placebo_feasibility"]["DC"]
    order = ("<10%", "10% to <50%", "50% or more")
    labels = [f"V2 target: {key}" for key in order] + ["Focused test: upper bound"]
    shares = [100 * tiers[key]["realized_share"] for key in order] + [100 * focus["max_attainable_share"]]
    fig = plt.figure(figsize=(8.8, 3.1))
    heading(fig, "The placebo matched worst at high doses",
            "DC's share of the requested removal. The focused row is a theoretical upper bound, not a realized dose.")
    ax = fig.add_axes((.29, .17, .62, .56))
    style_axis(ax)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
    ax.set_ylim(3.55, -.55)
    ax.set_yticks(range(len(labels)), labels)
    ax.axhline(2.5, color=GRID, linewidth=1)
    for i, share in enumerate(shares):
        color = ORANGE if i == len(labels) - 1 else BLUE
        ax.barh(i, share, height=.48, color=color, zorder=3, hatch="///" if i == 3 else "")
        ax.text(share + 1.5, i, f"{share:.1f}%", va="center", color=color, fontsize=9.5,
                weight="bold", clip_on=False)
    save(fig, "placebo-dose", "V2 placebo matching fell from 92.3 to 46.3%; focused exact-match upper bound was 2.1%.")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    for plot in (preference, exposure, outcomes, placebo):
        plot()

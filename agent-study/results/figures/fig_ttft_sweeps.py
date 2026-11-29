"""Plot later-turn TTFT medians and ranges from the twelve full sweeps."""
import json
import sys
from pathlib import Path
from statistics import median

from fig_ttft import OUTPUT, SESSIONS, STUDY, STYLES, Figure, FigureCanvasPdf, mpl

sys.path.insert(0, str(STUDY))
from summarize import percentile

RUNS = {
    "C1": (None, "20261126T202631.742740Z", "20261127T064122.311200Z"),
    "C2": ("20261127T072909.617020Z", "20261129T044241.622745Z", "20261129T061725.335253Z"),
    "C3": ("20261128T181103.552840Z", "20261129T181046.913348Z", "20261129T182149.703497Z"),
    "C4": ("20261128T184543.363766Z", "20261129T053809.289888Z", "20261129T064043.730328Z"),
}
HISTORICAL = dict(zip(SESSIONS, ("053812.727870", "053929.020067", "054109.956456",
                                 "054324.907749", "054700.400354")))


def measurement(config, sessions, run):
    folder = Path("results") / config
    if run is None:
        turns = folder / f"full-S{sessions}-T8-20261126T{HISTORICAL[sessions]}Z" / "turns.jsonl"
        summary = Path("results/summary.md")
        prefix = f"| C1 | historical-full | {sessions} |"
        row, = (s for s in (STUDY / summary).read_text().splitlines() if s.startswith(prefix))
        expected = row.split("|")[5].split("/")[1].strip()
        source = dict(summary=str(summary), row=prefix)
    else:
        manifest = json.loads((STUDY / folder / f"sweep-{run}.json").read_text())
        result = Path(manifest["results"][str(sessions)])
        turns = result.with_name("turns.jsonl")
        expected = json.loads((STUDY / result).read_text())["later_p95"]
        source = dict(result=str(result), field="later_p95")
    with (STUDY / turns).open() as stream:
        value = percentile([r["ttft_seconds"] for r in map(json.loads, stream)
                            if 2 <= r["turn"] <= 8 and not r["error"]], 0.95)
    if (f"{value:.3f}" if run is None else value) != expected:
        raise ValueError(f"{turns}: computed {value}, expected {expected}")
    return dict(later_p95=value, turns=str(turns), **source)


def main():
    records = []
    with mpl.rc_context({"font.size": 9, "pdf.fonttype": 42}):
        fig = Figure(figsize=(5, 3), layout="constrained")
        FigureCanvasPdf(fig)
        ax = fig.subplots()
        for (config, runs), offset in zip(RUNS.items(), (-1.2, -0.4, 0.4, 1.2)):
            centers, lower, upper = [], [], []
            for sessions in SESSIONS:
                sweeps = [measurement(config, sessions, run) for run in runs]
                values = [s["later_p95"] for s in sweeps]
                mid = median(values)
                records.append(dict(config=config, sessions=sessions, sweeps=sweeps,
                                    median=mid, lowest=min(values), highest=max(values)))
                centers.append(mid)
                lower.append(mid - min(values))
                upper.append(max(values) - mid)
            color, marker, style = STYLES[config]
            x = [n + offset for n in SESSIONS]
            ax.plot(x, centers, label=config, color=color, linestyle=style, marker=marker,
                    markersize=4, markerfacecolor="none", linewidth=1.4)
            ax.errorbar(x, centers, yerr=[lower, upper], fmt="none", ecolor=color,
                        capsize=1.5, elinewidth=0.9)
        ax.set(xlabel="Sessions", ylabel="Later-turn p95 TTFT, s", xticks=SESSIONS,
               ylim=(0, 60), yticks=range(0, 61, 10))
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.legend(loc="upper left", frameon=False, ncols=2)
        fig.savefig(OUTPUT / "fig_ttft_sweeps.pdf", metadata={"CreationDate": None})
    (OUTPUT / "fig_ttft_sweeps_values.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

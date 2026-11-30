"""Draw and validate the full-width TTFT figure in PDF point coordinates."""
import json
import math
import re
import subprocess

from matplotlib.text import Text
from matplotlib.transforms import Bbox
from fig_ttft import OUTPUT, SESSIONS, STYLES, Figure, FigureCanvasPdf, mpl


def main():
    rows = json.loads((OUTPUT / "fig_ttft_sweeps_values.json").read_text())
    check = dict(matplotlib=mpl.__version__, points=[], text=[])
    paths, boxes = [], []
    with mpl.rc_context({"font.size": 8, "pdf.fonttype": 42}):
        fig = Figure(figsize=(6.5, 2.2), layout="constrained")
        FigureCanvasPdf(fig)
        ax = fig.subplots()
        for (config, (color, marker, style)), offset in zip(STYLES.items(), (-1.2, -.4, .4, 1.2)):
            group = [r for r in rows if r["config"] == config]
            assert [r["sessions"] for r in group] == list(SESSIONS)
            x = [n + offset for n in SESSIONS]
            y = [r["median"] for r in group]
            line, = ax.plot(x, y, label=config, color=color, linestyle=style, marker=marker,
                            markersize=4, markerfacecolor="none", linewidth=1.4)
            errors = [[abs(r[k] - r["median"]) for r in group] for k in ("lowest", "highest")]
            _, caps, bars = ax.errorbar(x, y, yerr=errors, fmt="none", ecolor=color,
                                        capsize=1.5, elinewidth=.9).lines
            paths.append((line.get_path(), .7))
            for bar in bars[0].get_paths():
                paths.append((bar, .45))
            for cap in caps:
                boxes.extend((p, 2.5) for p in cap.get_xydata())
            for r, (px, py), segment in zip(group, line.get_xydata(), bars[0].get_segments()):
                lo, hi = segment[:, 1]
                assert px == r["sessions"] + offset and py == r["median"]
                assert all(math.isclose(v, r[k], abs_tol=1e-14) for v, k in
                           [(lo, "lowest"), (hi, "highest")])
                boxes.append(((px, py), 3.5))
                check["points"].append(dict(config=config, sessions=r["sessions"], x=px,
                                            center=py, lower=lo, upper=hi, median=r["median"],
                                            lowest=r["lowest"], highest=r["highest"]))
        ax.set(xlabel="Sessions", ylabel="Later-turn p95 TTFT, s", xticks=SESSIONS,
               ylim=(0, 60), yticks=range(0, 61, 10))
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dddddd", linewidth=.5)
        ax.legend(loc="upper left", frameon=False, ncols=4)

        def inspect_draw(event):
            items = []
            for label in fig.findobj(Text):
                if not label.get_visible() or not label.get_text():
                    continue
                bbox = label.get_window_extent(event.renderer)
                overlap = any(ax.transData.transform_path(path).intersects_bbox(
                    bbox.padded(radius), filled=False) for path, radius in paths)
                for point, radius in boxes:
                    cx, cy = ax.transData.transform(point)
                    overlap |= bbox.overlaps(Bbox.from_extents(cx-radius, cy-radius,
                                                              cx+radius, cy+radius))
                items.append(dict(text=label.get_text(), bbox_pt=list(bbox.extents),
                                  overlap=bool(overlap)))
            check["text"] = items

        fig.canvas.mpl_connect("draw_event", inspect_draw)
        pdf = OUTPUT / "fig_ttft_sweeps_wide.pdf"
        fig.savefig(pdf, metadata={"CreationDate": None})
    info = subprocess.check_output(["pdfinfo", "-box", pdf], text=True)
    check["MediaBox"] = list(map(float, re.search(r"^MediaBox:(.*)$", info, re.M)[1].split()))
    assert check["MediaBox"] == [0, 0, 468, 158.4]
    assert check["text"] and not any(item["overlap"] for item in check["text"])
    pdf.with_name(pdf.stem + "_check.json").write_text(json.dumps(check, indent=2) + "\n")


if __name__ == "__main__":
    main()

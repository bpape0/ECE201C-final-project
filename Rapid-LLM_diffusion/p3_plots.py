"""ECE201C Project 3: plots from the CSVs that p3_experiments.py writes (needs matplotlib)."""
import csv, math, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "p3_results") + os.sep
def load(n): return list(csv.DictReader(open(R + n + ".csv")))

# ---- Figure 1: sweep heatmap (diverging: blue = block diffusion faster, red = slower, gray = equal)
s = load("sweep")
pairs = [(4, 2), (8, 4), (16, 8), (8, 2), (16, 4), (32, 8), (16, 2), (32, 4), (32, 2)]  # by tokens per call
batches = [1, 8, 16, 32, 64]
val = {(int(x["block_size"]), int(x["refine_rounds"]), int(x["batch"])): float(x["decode_speedup_vs_normal"]) for x in s if x["schedule"] != "normal"}
cmap = LinearSegmentedColormap.from_list("div", ["#d03b3b", "#eeb3ae", "#f0efec", "#a9c8ef", "#2a78d6"])
fig, ax = plt.subplots(figsize=(10.4, 6.2), dpi=200, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
for i, (b, r) in enumerate(pairs):
    for j, B in enumerate(batches):
        v = val[(b, r, B)]
        t = max(-1.0, min(1.0, math.log2(v) / 2.0))  # clip at 4x either way
        color = cmap(0.5 + 0.5 * t)
        ax.add_patch(plt.Rectangle((j + 0.03, i + 0.05), 0.94, 0.9, color=color, lw=0))
        strong = abs(t) > 0.62
        ax.text(j + 0.5, i + 0.5, f"{v:.2f}x", ha="center", va="center", fontsize=16, color="#ffffff" if strong else INK, fontweight="600" if v >= 1 else "400")
ax.set_xlim(0, len(batches)); ax.set_ylim(len(pairs), 0)
ax.set_xticks([j + 0.5 for j in range(len(batches))]); ax.set_xticklabels([str(B) for B in batches], color=INK)
ax.set_yticks([i + 0.5 for i in range(len(pairs))])
ax.set_yticklabels([f"b = {b}, R = {r}   ({b/(r+1):.1f} tokens/call)" for b, r in pairs], color=INK)
ax.xaxis.tick_top(); ax.xaxis.set_label_position("top")
ax.set_xlabel("Batch size", color=INK2, labelpad=10)
ax.tick_params(length=0)
for sp in ax.spines.values(): sp.set_visible(False)
fig.tight_layout()
fig.savefig(R + "sweep_heatmap.png", facecolor=SURFACE)

# ---- Figure 2: hardware lines
h = load("hardware")
fig, ax = plt.subplots(figsize=(9.6, 5.6), dpi=200, facecolor=SURFACE)
ax.set_facecolor(SURFACE)
series = [("h100", "H100", ORANGE), ("a100", "A100", BLUE), ("a100_bw3x", "A100, 3x HBM bandwidth", AQUA)]
xs = list(range(len(batches)))
ax.axhline(1.0, color=INK2, lw=1.2, ls=(0, (4, 3)))
ax.text(0.02, 1.03, "normal decode = 1.0", color=INK2, fontsize=13, va="bottom")
for key, label, color in series:
    ys = [float(x["decode_speedup_vs_normal"]) for B in batches for x in h if x["hardware"] == key and int(x["batch"]) == B and x["schedule"] != "normal" and x["refine_rounds"] == "4"]
    ax.plot(xs, ys, color=color, lw=2.4, marker="o", ms=8, mec=SURFACE, mew=2, label=label)
    ax.text(xs[-1] + 0.12, ys[-1], f"{label}  {ys[-1]:.2f}x", color=INK, fontsize=13.5, va="center")
ax.set_xticks(xs); ax.set_xticklabels([str(B) for B in batches])
ax.set_xlim(-0.2, 5.9); ax.set_ylim(0.4, 1.75)
ax.set_xlabel("Batch size", color=INK2); ax.set_ylabel("Decode speedup over normal decode", color=INK2)
ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
ax.tick_params(colors=INK2, length=0)
for sp in ("left", "bottom"): ax.spines[sp].set_color(GRID)
ax.legend(loc="lower left", frameon=False, fontsize=13)
fig.tight_layout()
fig.savefig(R + "hardware_lines.png", facecolor=SURFACE)
print("ok")

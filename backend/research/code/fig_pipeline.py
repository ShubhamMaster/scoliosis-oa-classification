"""Block diagram of the serving pipeline (matplotlib only). Writes 07_figures_tables/fig_pipeline.{pdf,png}."""
from pathlib import Path

from common import FIGURES_DIR

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

FIG = FIGURES_DIR
COL_W = 3.45
FS = 5.6
plt.rcParams.update({"font.family": "serif"})

fig, ax = plt.subplots(figsize=(COL_W, 3.0))
ax.set_xlim(0, 10)
ax.set_ylim(0, 8.0)
ax.axis("off")


def box(x, y, w, h, text, fc="#f2f2f2"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06", fc=fc, ec="black", lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color="black"))


# row 1: input -> preprocessing -> router
box(0.1, 6.3, 2.6, 1.5, "Radiograph\n8/16-bit\nany size")
box(3.0, 6.3, 3.9, 1.5, "Preprocessing\ncrop · CLAHE · bilateral\nletterbox · normalise")
box(7.2, 6.3, 2.7, 1.5, "Region router\nMobileNetV3-\nsmall", fc="#e8eef7")
arrow(2.7, 7.05, 3.0, 7.05)
arrow(6.9, 7.05, 7.2, 7.05)
# row 2: branches
box(0.1, 3.3, 4.7, 1.9, "Spine branch (ResNet-50)\nCobb band (4 classes)\n+ angle regression head\n+ geometric midline trace", fc="#e8f3ea")
box(5.2, 3.3, 4.7, 1.9, "Knee branch\n(DenseNet-121)\nKL grade 0–4", fc="#fbeee6")
arrow(7.9, 6.3, 2.9, 5.2)
arrow(8.9, 6.3, 7.9, 5.2)
ax.text(5.1, 5.75, "spine", fontsize=FS, ha="center", va="bottom")
ax.text(8.75, 5.75, "knee", fontsize=FS, ha="center", va="bottom")
# row 3: explanation + report
box(0.1, 0.3, 4.7, 1.9, "Grad-CAM\n(shares the branch forward pass)\nheat-map · attended regions")
box(5.2, 0.3, 4.7, 1.9, "Report\ngrade · probabilities · uncertainty\nquality flags · timings\ndisclaimer")
arrow(2.45, 3.3, 2.45, 2.2)
arrow(7.55, 3.3, 7.55, 2.2)
arrow(4.8, 1.25, 5.2, 1.25)

fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig_pipeline.pdf")
fig.savefig(FIG / "fig_pipeline.png", dpi=300)
print("wrote fig_pipeline")

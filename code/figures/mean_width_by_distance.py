"""Figure 1: worst separation in mean capacity use in the two-firm example.

Drawn from the formula of Section 11, "An exact two-firm calculation":
with two identical channels, c_i(x) = x, L_i = 1 and omega(h) = min(3h/4, 3/16),
the common width is u(r) = min(1, 8r, 2r + c), with c = 3/8 if neither channel
is measured and c = 3/16 if both are. With weights (1/2, 1/2) the mean width is u(r).
Black and grey lines, no colour.

Run from the repository root:  python3 -I -B code/figures/mean_width_by_distance.py
Writes paper/mean_width_by_distance.pdf (the file included by the paper).
"""
import os
import sys
from fractions import Fraction as Fr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "mean_width_by_distance.pdf")


def u(r, c):
    return min(1, 8 * r, 2 * r + c)


C_NONE = Fr(3, 8)
C_BOTH = Fr(3, 16)

# Exact checks of the two marked values and the kinks.
assert u(Fr(1, 8), C_NONE) == Fr(5, 8)
assert u(Fr(1, 8), C_BOTH) == Fr(7, 16)
kinks_none = [Fr(0), Fr(1, 16), Fr(5, 16), Fr(1, 2)]
kinks_both = [Fr(0), Fr(1, 32), Fr(13, 32), Fr(1, 2)]
assert [u(r, C_NONE) for r in kinks_none] == [0, Fr(1, 2), 1, 1]
assert [u(r, C_BOTH) for r in kinks_both] == [0, Fr(1, 4), 1, 1]

plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot([float(r) for r in kinks_none], [float(u(r, C_NONE)) for r in kinks_none],
        color="black", lw=1.6, ls="-", label="No audits")
ax.plot([float(r) for r in kinks_both], [float(u(r, C_BOTH)) for r in kinks_both],
        color="0.45", lw=1.6, ls=(0, (5, 3)), label="Both audits")
ax.axvline(1 / 8, color="0.6", lw=0.8, ls=":")
ax.plot([1 / 8], [5 / 8], marker="o", ms=4, color="black")
ax.plot([1 / 8], [7 / 16], marker="o", ms=4, color="0.45")
ax.annotate("5/8", (1 / 8, 5 / 8), xytext=(-18, 8), textcoords="offset points")
ax.annotate("7/16", (1 / 8, 7 / 16), xytext=(2, -14), textcoords="offset points")
ticks = [0, 1 / 8, 1 / 4, 3 / 8, 1 / 2]
ax.set_xticks(ticks)
ax.set_xticklabels(["0", "1/8", "1/4", "3/8", "1/2"])
ax.set_yticks([0, 1 / 4, 1 / 2, 3 / 4, 1])
ax.set_yticklabels(["0", "1/4", "1/2", "3/4", "1"])
ax.set_xlim(0, 0.5)
ax.set_ylim(0, 1.06)
ax.set_xlabel("Distance to nearest observed policy")
ax.set_ylabel("Mean output width")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower right", frameon=False)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/mean_width_by_distance.pdf")
print("checked exactly: u(1/8) = 5/8 (no audit) and 7/16 (both audits); kinks (1/16, 1/2), (5/16, 1), (1/32, 1/4), (13/32, 1)")
print("RESULT: PASS")
sys.exit(0)

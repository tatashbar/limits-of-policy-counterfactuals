"""Figure 3: minimax expected regret against pilot accuracy in the joint-budget example.

Drawn from the formula of Section 31 ("One budget for two interacting reforms") at pilot cost
c = 1/4 (cap 9/4): Gamma = 7/2,
    (a, b) = (3/2 + 3(1 - h), 0) if h <= 4/5,   (3/2, 5(1 - h)) if h >= 4/5,
    zeta = Gamma / (a + Gamma - b),   R* = zeta a,
with h = q for randomized adaptive purchases (c <= 1/4) and h = 1/2 for randomized fixed
purchases. Closed forms: R*(q) = 7(9 - 6q)/(32 - 12q) for q <= 4/5 and 21/(20q) for q >= 4/5
(adaptive); 21/13 for every q (fixed).
Checked exactly: R*(1/2) = 21/13, R*(4/5) = 21/16 (both cases of the formula, zeta = 5/8 and
7/8), R*(1) = 21/20, the fixed value 21/13, and at q = 4/5 the probability 3/8 of funding both
reforms at once.
Black and grey lines, no colour.

Run from the repository root:  python3 -I -B code/figures/regret_by_accuracy.py
Writes paper/regret_by_accuracy.pdf (the file included by the paper).
"""
import os
import sys
from fractions import Fraction as Fr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "regret_by_accuracy.pdf")

GAMMA = Fr(7, 2)


def value(h, case=None):
    """(zeta, R*) of the formula; case 1 or 2 forces one branch (both are valid at h = 4/5)."""
    if case == 1 or (case is None and h <= Fr(4, 5)):
        a, b = Fr(3, 2) + 3 * (1 - h), Fr(0)
    else:
        a, b = Fr(3, 2), 5 * (1 - h)
    zeta = GAMMA / (a + GAMMA - b)
    return zeta, zeta * a


def adaptive(q):
    return value(q)[1]


FIXED = value(Fr(1, 2))[1]

ok = adaptive(Fr(1, 2)) == Fr(21, 13) and FIXED == Fr(21, 13) and adaptive(Fr(1)) == Fr(21, 20)
z1, r1 = value(Fr(4, 5), 1)
z2, r2 = value(Fr(4, 5), 2)
ok &= (z1, r1, z2, r2) == (Fr(5, 8), Fr(21, 16), Fr(7, 8), Fr(21, 16)) and 1 - z1 == Fr(3, 8)
qs = [Fr(1, 2) + Fr(k, 200) for k in range(101)]
ok &= all(adaptive(q) == (7 * (9 - 6 * q) / (32 - 12 * q) if q <= Fr(4, 5) else Fr(21, 20) / q) for q in qs)
ok &= all(adaptive(a) > adaptive(b) for a, b in zip(qs, qs[1:]))        # strictly decreasing in q
assert ok

plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.2, 3.4))
ax.plot([float(q) for q in qs], [float(adaptive(q)) for q in qs], color="black", lw=1.6, ls="-",
        label="Adaptive purchases")
ax.plot([0.5, 1.0], [float(FIXED)] * 2, color="0.45", lw=1.6, ls=(0, (5, 3)),
        label="Fixed purchases")
ax.plot([0.8], [21 / 16], marker="o", ms=4, color="black")
ax.annotate("21/16 at q = 4/5", (0.8, 21 / 16), xytext=(6, 6), textcoords="offset points")
ax.annotate("21/13", (1.0, 21 / 13), xytext=(-30, 5), textcoords="offset points", color="0.3")
ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
ax.set_xticklabels(["1/2", "3/5", "7/10", "4/5", "9/10", "1"])
ax.set_yticks([1.0, 1.2, 1.4, 1.6])
ax.set_yticklabels(["1", "6/5", "7/5", "8/5"])
ax.set_xlim(0.5, 1.0)
ax.set_ylim(0.98, 1.72)
ax.set_xlabel("Pilot accuracy q")
ax.set_ylabel("Minimax expected regret")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="lower left", frameon=False)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/regret_by_accuracy.pdf")
print("checked exactly: R*(1/2) = 21/13, R*(4/5) = 21/16 with zeta = 5/8 or 7/8, R*(1) = 21/20,"
      " fixed purchases 21/13, both reforms at once with probability 3/8 at q = 4/5;"
      " closed forms at q = 1/2 + k/200, k = 0..100; R* decreasing in q")
print("RESULT: PASS")
sys.exit(0)

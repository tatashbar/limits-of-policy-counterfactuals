"""Figure 2: the gaps between the two economies of the announcement example, date by date.

Drawn from the formulas of Sections 19 ("A sharp bound for an entire trajectory") and 23 ("A
subsidy announcement"): two identical firms, c_i(x) = x, known reciprocal spillover
F(v) = (v - 1/2)/4 (so psi(h) = h/4), beta = 2/3, R = diag(1/2, 3/4), each column of B equal
to (1/2, 1/4), historical subsidies -1 and 0, L_i = 0, ell_i = (1, 1); the announced rule
pays 1/4 at date one. Then
    e_d = sum_k beta^k delta_{d+k} ell' R^{k-1} B_i,   u_d = min(1, 2 e_d / (1 - 1/4)),
    V_0 = 0,  V_{d+1} = R V_d + B u_d,
so the investment gap is 1/3 at date zero and 0 afterwards, and the capital and
institutional-capacity gaps are (1/3)(1/2)^(d-1) and (1/6)(3/4)^(d-1) from date one on.
Also checked exactly: the bound with lambda = 1/2 and all four weights 1/4 is 1/12 at date
zero, 11/96 through date one and 23/180 over the infinite path.
Black and grey lines, no colour.

Run from the repository root:  python3 -I -B code/figures/announcement_paths.py
Writes paper/announcement_paths.pdf (the file included by the paper).
"""
import os
import sys
from fractions import Fraction as Fr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "paper", "announcement_paths.pdf")

beta = Fr(2, 3)
R = [Fr(1, 2), Fr(3, 4)]          # diagonal of R
Bc = [Fr(1, 2), Fr(1, 4)]         # each column of B
ell = [Fr(1), Fr(1)]
DATES = 9                         # dates 0..8 are drawn
H = 40                            # horizon of the computation (all distances vanish after date 1)
S = [Fr(-1), Fr(0)]
target = [Fr(0), Fr(1, 4)] + [Fr(0)] * (H - 2)
delta = [min(abs(s - h) for h in S) for s in target]

e = []
for d in range(H):
    tot = Fr(0)
    for k in range(1, H - d):
        tot += beta ** k * delta[d + k] * sum(ell[j] * R[j] ** (k - 1) * Bc[j] for j in range(2))
    e.append(tot)
u = [min(Fr(1), 2 * ed / (1 - Fr(1, 4))) for ed in e]          # symmetric fixed point of T_d
V = [[Fr(0), Fr(0)]]
for d in range(H - 1):
    V.append([R[j] * V[-1][j] + Bc[j] * 2 * u[d] for j in range(2)])   # B u with two equal coordinates

ok = True
ok &= e[0] == Fr(1, 8) and u[0] == Fr(1, 3) and all(x == 0 for x in u[1:])
ok &= all(V[d] == [Fr(1, 3) * Fr(1, 2) ** (d - 1), Fr(1, 6) * Fr(3, 4) ** (d - 1)] for d in range(1, H))
lam, w = Fr(1, 2), Fr(1, 4)
term = [(1 - lam) * lam ** d * w * (2 * u[d] + V[d][0] + V[d][1]) for d in range(H)]
tail = (1 - lam) * w * (Fr(1, 3) * lam ** H * Fr(1, 2) ** (H - 1) / (1 - lam / 2)
                        + Fr(1, 6) * lam ** H * Fr(3, 4) ** (H - 1) / (1 - lam * Fr(3, 4)))
ok &= term[0] == Fr(1, 12) and term[0] + term[1] == Fr(11, 96) and sum(term) + tail == Fr(23, 180)
assert ok

plt.rcParams.update({"font.size": 10, "font.family": "serif", "mathtext.fontset": "cm",
                     "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(6.2, 3.4))
dates = list(range(DATES))
ax.plot(dates, [float(u[d]) for d in dates], color="black", lw=1.6, ls="-",
        marker="o", ms=4, label="Investment")
ax.plot(dates, [float(V[d][0]) for d in dates], color="0.35", lw=1.6, ls=(0, (5, 3)),
        marker="s", ms=4, label="Capital")
ax.plot(dates, [float(V[d][1]) for d in dates], color="0.6", lw=1.6, ls=(0, (1.5, 2)),
        marker="^", ms=4, label="Institutional capacity")
ax.set_xticks(dates)
ax.set_yticks([0, 1 / 12, 1 / 6, 1 / 4, 1 / 3])
ax.set_yticklabels(["0", "1/12", "1/6", "1/4", "1/3"])
ax.set_xlim(-0.2, DATES - 0.8)
ax.set_ylim(-0.01, 0.36)
ax.set_xlabel("Date (the rule is announced at date 0 and pays at date 1)")
ax.set_ylabel("Gap between the two economies")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, metadata={"CreationDate": None, "Creator": None, "Producer": None})
print("wrote paper/announcement_paths.pdf")
print("gaps by date (investment, capital, institutional capacity):")
for d in dates:
    print("   ", d, u[d], V[d][0], V[d][1])
print("checked exactly: e_0 = 1/8, investment gap 1/3 then 0, stock gaps (1/3)(1/2)^(d-1) and (1/6)(3/4)^(d-1);"
      " bound 1/12 at date zero, 11/96 through date one, 23/180 over the infinite path")
print("RESULT: PASS")
sys.exit(0)

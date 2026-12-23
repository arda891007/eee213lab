import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# Parameters (Ideal single-diode solar cell at 300 K)
I_ph = 3.5       # A
I_0 = 1e-10      # A
n = 1.2          # dimensionless
V_T = 0.02585    # V
a = n * V_T      # V

def I_cell(V):
    return I_ph - I_0 * (np.exp(V / a) - 1.0)

def P_cell(V):
    return V * I_cell(V)

def f(V):
    return I_ph + I_0 - I_0 * (1.0 + V / a) * math.exp(V / a)

def df(V):
    return -(I_0 / a) * (2.0 + V / a) * math.exp(V / a)

# 1. Newton-Raphson method
V = 0.60
tol = 1e-10
max_iter = 50

print("=== Newton-Raphson Iterations ===")
print("Iter | V (V)        | |f(V)| (A) | |dV| (V)")

for k in range(1, max_iter + 1):
    dV = -f(V) / df(V)
    V = V + dV
    res = abs(f(V))
    print(f"{k:2d}   | {V:.10f} | {res:.2e}   | {abs(dV):.2e}")
    if res < tol and abs(dV) < tol:
        break

V_mp = V
I_mp = float(I_cell(V_mp))
P_mp = float(P_cell(V_mp))
R_L = V_mp / I_mp
V_oc = a * math.log(I_ph / I_0 + 1.0)

print("\n=== Final Result ===")
print(f"V_mp = {V_mp:.6f} V, I_mp = {I_mp:.6f} A, P_mp = {P_mp:.6f} W, R_L = {R_L:.4f} ohm")

# 2. Central finite-difference check (h = 1e-6 V)
h = 1e-6
diffs = [abs(df(pt) - (f(pt + h) - f(pt - h)) / (2 * h)) for pt in (0.60, V_mp)]
print("\n=== Verification ===")
print(f"Finite-difference max |diff| (h=1e-6 V): {max(diffs):.2e} A/V")

# 3. Independent check (scipy.optimize.brentq)
V_brentq = brentq(f, 0.0, 0.75, xtol=1e-15, rtol=1e-15)
print(f"Independent check (brentq): V_mp = {V_brentq:.6f} V, |diff| = {abs(V_mp - V_brentq):.2e} V")

# 4. Save results figure
fig_dir = Path("figures")
fig_dir.mkdir(parents=True, exist_ok=True)

V_grid = np.linspace(0.0, V_oc, 400)
I_grid = I_cell(V_grid)
P_grid = P_cell(V_grid)

fig, ax1 = plt.subplots(figsize=(7, 4.5))
color_p = "#1f77b4"
color_i = "#d62728"

ax1.plot(V_grid, P_grid, color=color_p, lw=2, label="Power P(V)")
ax1.scatter([V_mp], [P_mp], color=color_p, zorder=5, s=50)
ax1.axvline(V_mp, color="gray", ls="--", lw=1)
ax1.annotate(
    f"MPP ({V_mp:.4f} V, {P_mp:.4f} W)",
    xy=(V_mp, P_mp),
    xytext=(V_mp - 0.32, P_mp - 0.25),
    arrowprops=dict(arrowstyle="->", color=color_p),
    fontsize=9,
)
ax1.set_xlabel("Voltage V (V)")
ax1.set_ylabel("Power P (W)", color=color_p)
ax1.tick_params(axis="y", labelcolor=color_p)
ax1.set_ylim(0, P_mp * 1.15)
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
ax2.plot(V_grid, I_grid, color=color_i, lw=2, ls="-.", label="Current I(V)")
ax2.scatter([V_mp], [I_mp], color=color_i, zorder=5, s=40)
ax2.set_ylabel("Current I (A)", color=color_i)
ax2.tick_params(axis="y", labelcolor=color_i)
ax2.set_ylim(0, I_ph * 1.15)

plt.title("Ideal Single-Diode Solar Cell: P-V and I-V Curves")
fig.tight_layout()
fig.savefig(fig_dir / "solar_mpp.png", dpi=150)
plt.close(fig)
print("Saved figure: figures/solar_mpp.png")


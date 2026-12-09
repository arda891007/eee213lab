import math
from scipy.optimize import brentq

# Parameters (Ideal single-diode solar cell at 300 K)
I_ph = 3.5       # A
I_0 = 1e-10      # A
n = 1.2          # dimensionless
V_T = 0.02585    # V
a = n * V_T      # V

def I_cell(V):
    return I_ph - I_0 * (math.exp(V / a) - 1.0)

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
I_mp = I_cell(V_mp)
P_mp = V_mp * I_mp
R_L = V_mp / I_mp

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

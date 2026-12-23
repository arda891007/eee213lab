# Numerical Problem: Ideal Single-Diode Solar Cell MPP

[Back to Home](index.md)

## 1. Problem Statement

Consider an ideal single-diode silicon photovoltaic cell (zero series resistance, infinite shunt resistance) operating at room temperature. The cell current-voltage ($I$-$V$) and power-voltage ($P$-$V$) relationships are:

$$I(V) = I_{ph} - I_0 \left(e^{V / a} - 1\right), \qquad P(V) = V \cdot I(V), \qquad a = n V_T$$

**Known parameters:**
- Photocurrent: $I_{ph} = 3.5\text{ A}$
- Diode saturation current: $I_0 = 1 \times 10^{-10}\text{ A}$
- Ideality factor: $n = 1.2$ (dimensionless)
- Thermal voltage: $V_T = 0.02585\text{ V}$

**Unknowns:** Maximum power point voltage $V_{mp}$ (V), current $I_{mp}$ (A), power $P_{mp}$ (W), and optimal load resistance $R_L = V_{mp}/I_{mp}$ ($\Omega$).

**Question:** Find the operating voltage $V_{mp}$ that maximizes output power $P(V)$.

## 2. Derivation

Setting the first derivative of power with respect to voltage to zero gives the residual equation $f(V) = 0$:

$$P(V) = V(I_{ph} + I_0) - I_0 V e^{V/a}$$

$$f(V) = \frac{dP}{dV} = I_{ph} + I_0 - I_0 \left(1 + \frac{V}{a}\right) e^{V/a} = 0$$

Differentiating $f(V)$ analytically with respect to $V$ gives the derivative used by Newton-Raphson:

$$f'(V) = -\frac{I_0}{a} \left(2 + \frac{V}{a}\right) e^{V/a}$$

## 3. Method

The root of $f(V) = 0$ is computed with the Newton-Raphson iteration:

$$V_{k+1} = V_k - \frac{f(V_k)}{f'(V_k)}$$

- **Initial guess:** $V_0 = 0.60\text{ V}$
- **Convergence criterion:** $\vert{}f(V)\vert{} < 1 \times 10^{-10}\text{ A}$ **and** $\vert{}\Delta V\vert{} < 1 \times 10^{-10}\text{ V}$
- **Maximum iterations:** `50` (count)
- **Script:** `code/numerical.py` (deterministic; no random seed)

## 4. Results

### Iteration Table

| Iter (count) | $V$ (V) | $\Vert{}f(V)\Vert{}$ (A) | $\Vert{}\Delta V\Vert{}$ (V) |
| ---: | ---: | ---: | ---: |
| 1 | 0.7728226258 | 1.68e+02 | 1.73e-01 |
| 2 | 0.7435659429 | 6.07e+01 | 2.93e-02 |
| 3 | 0.7153657675 | 2.14e+01 | 2.82e-02 |
| 4 | 0.6897642272 | 7.05e+00 | 2.56e-02 |
| 5 | 0.6698920564 | 1.91e+00 | 1.99e-02 |
| 6 | 0.6594211449 | 2.99e-01 | 1.05e-02 |
| 7 | 0.6570834645 | 1.15e-02 | 2.34e-03 |
| 8 | 0.6569866292 | 1.86e-05 | 9.68e-05 |
| 9 | 0.6569864711 | 4.95e-11 | 1.58e-07 |
| 10 | 0.6569864711 | 3.11e-15 | 4.20e-13 |

**Final MPP values:**
- $V_{mp} = 0.656986\text{ V}$
- $I_{mp} = 3.342196\text{ A}$
- $P_{mp} = 2.195778\text{ W}$
- $R_L = 0.1966\ \Omega$

![Ideal Single-Diode Solar Cell P-V and I-V Curves](figures/solar_mpp.png)
*Figure 1: Ideal single-diode solar cell P–V and I–V curves showing a unique maximum power point at $V_{mp} = 0.656986\text{ V}$, $I_{mp} = 3.342196\text{ A}$, and $P_{mp} = 2.195778\text{ W}$ (10 Newton–Raphson iterations, matching `brentq` to $0.00\text{e+00 V}$).*

## 5. Verification

- **Central finite-difference derivative check** ($h = 10^{-6}\text{ V}$, evaluated at $V = 0.60\text{ V}$ and $V_{mp}$): maximum absolute difference `3.08e-08 A/V`.
- **Independent solver check** (`scipy.optimize.brentq` on `[0.0, 0.75] V`, `xtol=1e-15`, `rtol=1e-15`): $V_{mp} = 0.656986\text{ V}$, absolute difference $\vert{}V_{\text{Newton}} - V_{\text{brentq}}\vert{} = 0.00\text{e+00 V}$.

## 6. Interpretation

- **Physical meaning:** At $V_{mp} = 0.656986\text{ V}$, the product $V \cdot I$ reaches its unique peak ($2.195778\text{ W}$). Connecting a resistive load matched to $R_L = 0.1966\ \Omega$ transfers maximum electrical power from the cell; operating away from $V_{mp}$ drops power sharply toward zero at open- or short-circuit conditions.
- **Limitation:** The ideal single-diode model neglects internal series resistance ($R_s$) and shunt leakage resistance ($R_{sh}$), as well as temperature rise under irradiance. In real cells, ohmic losses lower $V_{mp}$ and the fill factor, so this model overestimates achievable power output.

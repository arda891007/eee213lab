# EEE213 Individual Term Project

**Student:** Arda Barkın Çakır  
**Repository:** [https://github.com/arda891007/eee213lab](https://github.com/arda891007/eee213lab)

## Numerical Problem Abstract

This study solves the maximum power point (MPP) of an ideal single-diode silicon solar cell using the Newton-Raphson method applied to the zero-derivative condition $dP/dV = 0$. Starting from $V_0 = 0.60\text{ V}$, the algorithm converges in 10 iterations (count) to $V_{mp} = 0.656986\text{ V}$, $I_{mp} = 3.342196\text{ A}$, and $P_{mp} = 2.195778\text{ W}$ (optimum load $R_L = 0.1966\ \Omega$). Analytical derivatives are verified by central finite differences (maximum difference $3.08 \times 10^{-8}\text{ A/V}$ at $h = 10^{-6}\text{ V}$), and the root matches `scipy.optimize.brentq` with difference $0.00 \times 10^{0}\text{ V}$.

## Machine Learning Comparison Abstract

This study compares three supervised regression models—k-Nearest Neighbours (k-NN), Random Forest, and Gradient Boosting (`HistGradientBoostingRegressor`)—against a mean dummy baseline to predict gas turbine energy yield (`TEY`, MWh) on the UCI Gas Turbine CO and NOx Emission dataset (36733 rows, count; 8 operating and ambient features). Using an 80/20 train/test split (29386/7347 rows, count; seed 42) and 5-fold cross-validation (count) inside scikit-learn pipelines, Gradient Boosting achieves the lowest 5-fold CV RMSE (`0.6208 +/- 0.0112 MWh`) and test RMSE (`0.6186 MWh`), outperforming Random Forest (`0.6298 MWh`), k-NN (`1.0130 MWh`), and Dummy (`15.6118 MWh`). Diagnostics confirm variance-limited learning curves, near-zero mean residuals (`0.0102 MWh`), and dominant sensitivity to compressor discharge pressure (`CDP`).

## Project Pages

- [Numerical Problem (`numerical.md`)](numerical.md)
- [Model Comparison (`model.md`)](model.md)
- [Presentation & Slides (`presentation.md`)](presentation.md)
- [Code & Reproducibility (`code.md`)](code.md)

## Dataset Source and Licence

- **Dataset:** Gas Turbine CO and NOx Emission Data Set, UCI Machine Learning Repository (2019), DOI: [10.24432/C5WC95](https://doi.org/10.24432/C5WC95).
- **Licence:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Attribution, licence link, and preprocessing notes are documented here, in `model.md`, and in `data/README.md`.

## AI-Use Statement

- **Tool and date:** Google Gemini, 23 December 2026.
- **Purpose:** Assistance with Python debugging, Matplotlib plotting syntax, Markdown formatting, and reviewing English phrasing and word limits.
- **What was used:** Selected helper snippets for ZIP loading, scikit-learn pipeline/diagnostic plots in `code/model.py` and `code/numerical.py`, plus Markdown structure suggestions adapted to my project.
- **How it was checked:** I reviewed and edited all code and documentation, ran both scripts locally on the downloaded UCI dataset, cross-checked the solar-cell MPP independently with finite differences and `scipy.optimize.brentq`, and reproduced identical RMSE metrics and figures in a fresh download test.


## References

1. "Gas Turbine CO and NOx Emission Data Set," UCI Machine Learning Repository, 2019, doi: 10.24432/C5WC95.
2. M. G. Villalva, J. R. Gazoli, and E. R. Filho, "Comprehensive approach to modeling and simulation of photovoltaic arrays," *IEEE Trans. Power Electron.*, vol. 24, no. 5, pp. 1198–1208, May 2009.
3. F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *J. Mach. Learn. Res.*, vol. 12, pp. 2825–2830, 2011.
4. P. Virtanen *et al.*, "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nature Methods*, vol. 17, pp. 261–272, 2020.
5. J. D. Hunter, "Matplotlib: A 2D graphics environment," *Comput. Sci. Eng.*, vol. 9, no. 3, pp. 90–95, May–Jun. 2007.

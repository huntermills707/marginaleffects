# R and Python API parity

This document records deliberate differences between the R and Python packages.
Matching names imply matching user-facing semantics unless noted below.

| Concept | R | Python | Status |
|---|---|---|---|
| Predictions, comparisons, slopes | Yes | Yes | Aligned core estimands |
| Average estimands | `avg_*` | `avg_*` | Aligned |
| Prediction scale | `type` | Adapter default | Planned adapter capability |
| Degrees of freedom | `df` | Adapter-provided | Deliberate Python default |
| Numerical derivative method | `numderiv` | Forward difference plus automatic/analytic paths | Different interface |
| Analytic Jacobian | Model methods and model matrix | Linear model-matrix plans | Partial; other plans fall back |
| Covariance of results | `vcov(x)`, `components(x, "jacobian")` | `x.vcov()`, `x.jacobian` | Aligned |
| `hypotheses()` on results | Yes | No | Use the `hypothesis` argument |
| Simulation inference/replay | Yes | No | Planned |
| Bootstrap/conformal inference | Yes | No | Planned |
| Bayesian posterior draws | Yes | No | Planned |
| Multiple imputation | Yes | No | Planned |
| Offset in a grid | Variables in `offset()`, e.g. `datagrid(t = 1)` | Columns `(offset)` and `(exposure)` (statsmodels), e.g. `datagrid(**{"(exposure)": 1})` | statsmodels formulas have no `offset()`. A grid holds `(offset)` at its mean, so for `offset=np.log(t)` it holds `log(t)` at its mean, where R holds `t` at its mean; `exposure=t` matches R. The columns do not follow `t` in `newdata`, as R's `offset(log(t))` does: set them too |

Python-specific API differences should be added here before release so structural
drift is not mistaken for an implementation bug.

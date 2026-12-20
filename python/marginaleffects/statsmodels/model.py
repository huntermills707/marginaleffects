import inspect

import numpy as np
import patsy
import polars as pl

from .. import formula as fml
from ..classes import ModelAbstract, ModelVault
from ..classes.model import predictions_to_frame
from ..docstrings import doc
from ..sanitize.utils import validate_types
from ..utils import ingest


def _fitted_exog_names(model):
    """Names of the fitted ``exog`` columns.

    ``exog_names`` can append extra parameters after the design columns (e.g.,
    OrderedModel thresholds), so keep only the first ``exog.shape[1]`` names.
    """
    names = list(getattr(model.model, "exog_names", None) or [])
    exog = getattr(model.model, "exog", None)
    if exog is not None and np.ndim(exog) == 2:
        names = names[: np.shape(exog)[1]]
    return names


def _fitted_design_spec(model):
    """Return the fitted Patsy DesignInfo or Formulaic ModelSpec, if any.

    Native formula fits store the spec on ``model.model.data`` (``model_spec``,
    or ``design_info`` in older statsmodels); ``fit_statsmodels()`` passes a
    Formulaic ``ModelMatrix`` whose ``model_spec`` stays on ``orig_exog``. A
    candidate is used only if it can produce every fitted ``exog`` column.
    """
    data = model.model.data
    exog_names = _fitted_exog_names(model)
    if not exog_names:
        return None
    candidates = (
        lambda: getattr(data, "model_spec", None),
        lambda: getattr(data, "design_info", None),
        lambda: getattr(getattr(data, "orig_exog", None), "model_spec", None),
    )
    for candidate in candidates:
        columns = getattr(candidate(), "column_names", None)
        if columns is not None and set(exog_names).issubset(columns):
            return candidate()
    return None


# Hidden columns of the model data that carry the fitted offset and exposure,
# named like R's ``model.frame()``. statsmodels uses offset 0 and exposure 1
# for any new ``exog``, so ``get_predict`` must pass them explicitly.
OFFSET_COLUMNS = {"offset": "(offset)", "exposure": "(exposure)"}


def _offset_columns(model):
    """The fitted offset and exposure, one value per fitted row.

    statsmodels stores the log of the exposure; the column holds the exposure
    itself, so that a grid holds it at its mean, and ``1`` means per unit.
    Models whose ``predict()`` lacks the keyword ignore it when fitting too
    (OLS, MNLogit, Logit's exposure), so it is ignored here, as is an offset
    of zeros (OrdinalGEE stores one even when none is given). An exposure of
    ones is kept, so that a grid can set another.
    """
    accepted = inspect.signature(model.model.predict).parameters
    nobs = np.shape(model.model.endog)[0]
    out = {}
    for keyword, column in OFFSET_COLUMNS.items():
        value = getattr(model.model, keyword, None)
        if value is None or keyword not in accepted:
            continue
        if keyword == "offset" and not np.any(value):
            continue
        # OrderedModel accepts a scalar offset.
        value = np.broadcast_to(np.asarray(value, dtype=float), (nobs,))
        out[column] = np.exp(value) if keyword == "exposure" else value
    return out


class ModelStatsmodels(ModelAbstract):
    def __init__(self, model, vault=None):
        if vault is None:
            vault = ModelVault()

        # Store pandas categorical orders before ingesting to preserve them
        pandas_categorical_orders = {}
        if hasattr(model.model.data, "frame"):
            for col in model.model.data.frame.columns:
                if (
                    hasattr(model.model.data.frame[col].dtype, "name")
                    and model.model.data.frame[col].dtype.name == "category"
                ):
                    pandas_categorical_orders[col] = model.model.data.frame[
                        col
                    ].cat.categories.tolist()

        vault.coef = np.array(model.params)  # multinomial models are 2d
        vault.coefnames = np.array(model.params.index.to_numpy())
        vault.formula = model.model.formula
        vault.modeldata = ingest(model.model.data.frame)
        offsets = _offset_columns(model)
        reserved = [x for x in offsets if x in vault.modeldata.columns]
        if reserved:
            raise ValueError(
                f"The data has columns {reserved}, which marginaleffects uses "
                "to store the offset and exposure of this model. Rename them."
            )
        if offsets:
            # Keep the rows statsmodels fit, so that each has its offset. It
            # drops rows with missing values, in the offset too.
            dropped = getattr(model.model.data, "missing_row_idx", None) or []
            nobs = len(next(iter(offsets.values())))
            # Truncated count models then drop the rows at or below the
            # truncation point, without recording them. ``data.endog`` still
            # has these rows.
            truncation = getattr(model.model, "truncation", None)
            fitted = None
            if truncation is not None:
                fitted = np.asarray(model.model.data.endog).ravel() > truncation
            if vault.modeldata.height - len(dropped) != (
                nobs if fitted is None else len(fitted)
            ):
                # GEE drops the rows missing in its formula without recording
                # them, and records the others among the rows that remain.
                vault.modeldata = fml.listwise_deletion(vault.formula, vault.modeldata)
            keep = np.delete(np.arange(vault.modeldata.height), dropped)
            vault.modeldata = vault.modeldata[keep]
            if fitted is not None and len(fitted) == vault.modeldata.height:
                vault.modeldata = vault.modeldata.filter(pl.Series(fitted))
            if vault.modeldata.height != nobs:
                raise ValueError(
                    f"The offset or exposure of this {type(model.model).__name__} "
                    f"model has {nobs} rows, and marginaleffects could not match "
                    f"them to the {vault.modeldata.height} rows of its data."
                )
            vault.modeldata = vault.modeldata.with_columns(
                pl.Series(k, v) for k, v in offsets.items()
            )
        self.offset_keywords = {k: v for k, v in OFFSET_COLUMNS.items() if v in offsets}
        vault.pandas_categorical_orders = pandas_categorical_orders
        vault.variable_names = [
            model.model.endog_names
        ] + fml.extract_patsy_variable_names(vault.formula, vault.modeldata)

        # Replay the fitted encoding: Formulaic and Patsy can order the same
        # interaction terms differently, and transforms have fitted state.
        spec = _fitted_design_spec(model)
        if isinstance(spec, patsy.DesignInfo):
            vault.design_info_patsy = spec
        elif spec is not None:
            vault.model_spec = spec
        elif vault.model_spec is None:
            vault.formula_engine = "patsy"
        super().__init__(model, vault)
        # The offset is held at its mean in a `datagrid`, like any number.
        for column in self.offset_keywords.values():
            self.set_variable_type(column, "numeric")

    def find_offsets(self):
        return list(self.offset_keywords.values())

    def get_exog(self, newdata: pl.DataFrame):
        """Build a prediction matrix with the fitted model's encoding.

        When the model has an offset or exposure, the last column is the
        offset of each row, ``offset + log(exposure)``, for ``get_predict``.
        statsmodels allows an exposure only with a log link, where it is this
        offset.
        """
        exog = self._get_design(newdata)
        columns = self.find_offsets()
        if not columns:
            return exog
        missing = [x for x in columns if x not in newdata.columns]
        if missing:
            raise ValueError(
                "This statsmodels model was fit with an offset or exposure, "
                f"but `newdata` lacks the columns {missing} which carry them. "
                "statsmodels formulas do not name the offset, so marginaleffects "
                "stores it in these columns of the model data. Omit `newdata`, "
                "build it with `datagrid(model=...)`, or add the columns: the "
                "offset on the scale of the linear predictor, and the exposure "
                "itself (not its log)."
            )
        offset = np.zeros(newdata.height)
        if "(offset)" in columns:
            offset += newdata["(offset)"].to_numpy()
        if "(exposure)" in columns:
            offset += np.log(newdata["(exposure)"].to_numpy())
        if not np.isfinite(offset).all():
            raise ValueError(
                f"The columns {columns} of `newdata` must have no missing value, "
                "and the exposure must be positive."
            )
        return np.column_stack([np.asarray(exog, dtype=float), offset])

    def _get_design(self, newdata: pl.DataFrame):
        if self.vault.design_info_patsy is not None:
            exog = patsy.build_design_matrices(
                [self.vault.design_info_patsy], newdata.to_pandas()
            )[0]
            return self._align_to_fitted(exog, exog.design_info.column_names)

        if self.vault.model_spec is not None:
            exog = self._replay_model_spec(newdata)
            return self._align_to_fitted(exog, exog.columns)

        # No fitted spec: rebuild from the formula. Patsy and Formulaic can
        # order the same columns differently, so align by name whenever the
        # rebuilt names cover the fitted ones.
        formula = self.get_formula()
        if self.vault.formula_engine == "patsy":
            exog = patsy.dmatrix(formula.split("~", 1)[1], newdata.to_pandas())
            columns = exog.design_info.column_names
        else:
            from ..formula import model_matrices

            _, exog = model_matrices(
                formula, newdata, formula_engine=self.get_formula_engine()
            )
            columns = getattr(exog, "columns", None)
        fitted_names = _fitted_exog_names(self.model)
        if columns is not None and fitted_names and set(fitted_names).issubset(columns):
            return self._align_to_fitted(exog, columns)
        return exog

    def _replay_model_spec(self, newdata):
        from formulaic.errors import FactorEvaluationError

        try:
            return self.vault.model_spec.get_model_matrix(
                newdata.to_pandas(), context={"np": np}
            )
        except FactorEvaluationError as exc:
            raise ValueError(
                "marginaleffects could not rebuild the design matrix of this "
                "statsmodels model with formulaic. Only columns of the data "
                "and `np` are available when building new design matrices. "
                "Check that `newdata` contains every variable in the formula. "
                "If the formula calls a user-defined function: statsmodels "
                "does not keep the namespace in which a formulaic formula was "
                "evaluated, so create the transformed variable as a data "
                "column before fitting, or fit with "
                "statsmodels.formula.options.formula_engine = 'patsy'. "
                f"Formulaic error: {exc}"
            ) from exc

    def _align_to_fitted(self, exog, columns):
        """Select and order rebuilt columns like the fitted ``exog``.

        A replayed specification can order columns differently from the
        fitted design (OrderedModel subsets the spec to drop its intercept),
        so match by name instead of position.
        """
        import pandas as pd

        columns = list(columns)
        fitted_names = _fitted_exog_names(self.model)
        position = {name: i for i, name in enumerate(columns)}
        missing = [name for name in fitted_names if name not in position]
        if missing:
            raise ValueError(
                "The design matrix rebuilt from the fitted formula specification "
                f"lacks these columns of the fitted model: {missing}. "
                f"Rebuilt columns: {columns}."
            )
        index = [position[name] for name in fitted_names]
        return pd.DataFrame(np.asarray(exog)[:, index], columns=fitted_names)

    def get_vcov(self, vcov=True):
        if isinstance(vcov, bool):
            if vcov is True:
                V = self.model.cov_params()
            else:
                V = None
        elif isinstance(vcov, str):
            # OLS/WLS/GLS have cov_HC0..cov_HC3 attributes directly
            lab = f"cov_{vcov}"
            if hasattr(self.model, lab):
                V = getattr(self.model, lab)
            # For all other statsmodels (GLM, Logit, Probit, Poisson, etc.),
            # robust vcov must be specified at fit time via cov_type=. If
            # the model was already fit with that cov_type, cov_params()
            # returns the robust matrix and vcov=True suffices.
            elif hasattr(self.model, "get_robustcov_results"):
                rob = self.model.get_robustcov_results(cov_type=vcov)
                V = rob.cov_params()
            else:
                raise ValueError(
                    f"This model does not support vcov='{vcov}' post-hoc. "
                    f"For non-linear statsmodels (GLM, Logit, Probit, etc.), "
                    f"specify robust standard errors at fit time:\n"
                    f"  model.fit(cov_type='{vcov}')\n"
                    f"Then use vcov=True in marginaleffects functions."
                )
        else:
            raise TypeError(
                '`vcov` must be a boolean, a string like "HC3", or a numpy array.'
            )

        if V is not None:
            V = np.array(V)
            n = len(self.get_coef().ravel())
            if V.shape != (n, n):
                raise ValueError(
                    f"vcov must be a square numpy array with dimensions equal to "
                    f"the number of coefficients ({n}). Got shape {V.shape}."
                )

        return V

    def _is_ordered_model(self):
        return "OrderedModel" in type(self.model.model).__name__

    def get_predict(self, params, newdata: pl.DataFrame):
        # ``newdata`` is a design matrix built by ``get_exog``.
        exog = newdata if isinstance(newdata, np.ndarray) else newdata.to_numpy()
        # ``get_exog`` puts the offset after the design columns.
        kwargs = {}
        if self.offset_keywords:
            kwargs["offset"] = exog[:, -1]
            exog = exog[:, :-1]
        if "exposure" in self.offset_keywords:
            # The exposure is in the offset. Passing None would make some
            # models use the fitted exposure (GeneralizedPoisson in
            # statsmodels 0.15), and they fail on an array.
            kwargs["exposure"] = 1
        # OrderedModel uses thresholds instead of an intercept. Designs aligned
        # to ``exog_names`` already lack it; an unaligned formula fallback in
        # ``get_exog`` may still include an intercept column.
        if self._is_ordered_model() and exog.shape[1] == self.model.model.k_vars + 1:
            exog = exog[:, 1:]
        p = self.model.model.predict(params, exog, **kwargs)
        return predictions_to_frame(p, sort_groups=True)  # sort: very important for SEs

    def get_df(self):
        return self.model.df_resid

    def get_analytic_args(self):
        if type(self.model.model).__name__ == "OLS":
            return {"model_type": "linear", "family": None, "link": None}
        return None

    def get_link_functions(self):
        inner_model = self.model.model
        # The analytic path uses the design without its offset columns.
        if type(inner_model).__name__ != "GLM" or self.offset_keywords:
            return None
        link = getattr(getattr(inner_model, "family", None), "link", None)
        linkinv = getattr(link, "inverse", None)
        mu_eta = getattr(link, "inverse_deriv", None)
        if not callable(linkinv) or not callable(mu_eta):
            return None
        return linkinv, mu_eta

    def get_exog_names(self, value):
        names = super().get_exog_names(value)
        if names is None:
            names = getattr(self.model.model, "exog_names", None)
        return None if names is None else list(names)


@doc("""
# `fit_statsmodels()`

Fit a statsmodels model with output that is compatible with pymarginaleffects.

This function streamlines the process of fitting statsmodels models by:
1. Parsing the formula
2. Handling missing values
3. Creating model matrices
4. Fitting the model with specified options

## Parameters

{models_formula}

- `data`: (pandas.DataFrame or polars.DataFrame) Dataframe with the response variable and predictors.

{models_categorical_requirement}

- `engine`: (callable) statsmodels model class (e.g., OLS, Logit).

{models_kwargs_engine}

- `kwargs_fit`: (dict, default={{}}) Additional arguments passed to the model's fit method.
    - Example: `{{'cov_type': 'HC3'}}`

{models_fit_returns_Statsmodels}

## Examples

```python
from marginaleffects import fit_statsmodels, get_dataset, predictions, slopes, comparisons

import statsmodels.api as sm

data = get_dataset("thornton")

# Model with robust standard errors
model_robust = fit_statsmodels(
    formula="outcome ~ distance + incentive",
    data=data,
    engine=sm.OLS,
    kwargs_fit={{"cov_type": "HC3"}}
)

predictions(model_robust)
slopes(model_robust)
comparisons(model_robust)
```

{models_notes_statsmodels}""")
@validate_types
def fit_statsmodels(
    formula: str, data: pl.DataFrame, engine, kwargs_engine=None, kwargs_fit=None
):
    kwargs_engine = {} if kwargs_engine is None else kwargs_engine
    kwargs_fit = {} if kwargs_fit is None else kwargs_fit
    d = fml.listwise_deletion(formula, data=data)
    y, X = fml.model_matrices(formula, d)
    mod = engine(endog=y, exog=X, **kwargs_engine)
    mod = mod.fit(**kwargs_fit)
    mod.model.formula = formula
    mod.model.data.frame = d
    vault = ModelVault(
        modeldata=d,
        formula=formula,
        package="statsmodels",
        model_spec=X.model_spec,
    )
    return ModelStatsmodels(mod, vault)

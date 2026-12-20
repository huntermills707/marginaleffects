"""statsmodels models with an offset or exposure, against R's
`glm(... + offset(log(t)))`. statsmodels formulas have no `offset()`, so the
models pass log(t) as `offset=`, or t as `exposure=`."""

import numpy as np
import pandas as pd
import polars as pl
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf
from polars.testing import assert_series_equal
from statsmodels.discrete.discrete_model import GeneralizedPoisson
from statsmodels.discrete.truncated_model import TruncatedLFPoisson
from statsmodels.miscmodels.ordinal_model import OrderedModel

from marginaleffects import avg_comparisons, avg_slopes, datagrid, predictions
from marginaleffects.plot.common import dt_on_condition

dat = pd.read_csv("tests/data/offset.csv")
poisson = sm.families.Poisson()
offset = {"offset": np.log(dat["t"])}
exposure = {"exposure": dat["t"]}

exposure_fits = {
    "glm exposure": lambda: smf.glm(
        "y ~ x + trt", dat, family=poisson, **exposure
    ).fit(),
    "poisson exposure": lambda: smf.poisson("y ~ x + trt", dat, **exposure).fit(disp=0),
}
count_fits = {
    "glm offset": lambda: smf.glm("y ~ x + trt", dat, family=poisson, **offset).fit(),
    "poisson offset": lambda: smf.poisson("y ~ x + trt", dat, **offset).fit(disp=0),
    **exposure_fits,
}
binary_fits = {
    "glm binomial": lambda: smf.glm(
        "z ~ x", dat, family=sm.families.Binomial(), offset=dat["off"]
    ).fit(),
    "logit": lambda: smf.logit("z ~ x", dat, offset=dat["off"]).fit(disp=0),
}


def compare(unknown, fixture):
    known = pl.read_csv(f"tests/r/test_statsmodels_offset_{fixture}.csv")
    assert_series_equal(known["estimate"], unknown["estimate"], check_names=False)
    assert_series_equal(
        known["std.error"], unknown["std_error"], check_names=False, rel_tol=1e-4
    )


@pytest.mark.parametrize("model", count_fits.values(), ids=count_fits.keys())
def test_count_observed(model):
    mod = model()
    compare(predictions(mod), "predictions_01")
    compare(avg_slopes(mod, variables="x"), "slopes_01")
    compare(avg_comparisons(mod, variables="trt"), "comparisons_01")


# R holds t at its mean in a grid, as Python holds the column `(exposure)`
@pytest.mark.parametrize("model", exposure_fits.values(), ids=exposure_fits.keys())
def test_count_grid(model):
    mod = model()
    grid = datagrid(model=mod, x=[-1, 1])
    compare(predictions(mod, newdata=grid), "predictions_02")
    grid = datagrid(model=mod, x=[-1, 1], **{"(exposure)": 1})
    compare(predictions(mod, newdata=grid), "predictions_03")


@pytest.mark.parametrize("model", binary_fits.values(), ids=binary_fits.keys())
def test_binary(model):
    mod = model()
    compare(predictions(mod), "logit_predictions_01")
    compare(avg_slopes(mod, variables="x"), "logit_slopes_01")


def test_missing_rows_keep_their_offset():
    d = dat.head(30).copy()
    d.loc[[2, 7], "x"] = np.nan
    d.index = [0, 0, *range(1, 29)]  # repeated index labels
    mod = smf.glm("y ~ x + trt", d, family=poisson, offset=np.log(d["t"])).fit()
    np.testing.assert_allclose(predictions(mod)["estimate"], mod.fittedvalues)


def test_newdata_without_offset_raises():
    mod = count_fits["glm offset"]()
    with pytest.raises(ValueError, match=r"lacks the columns \['\(offset\)'\]"):
        predictions(mod, newdata=dat)


def test_missing_exposure_drops_the_row():
    d = dat.head(30).copy()
    d.loc[[2, 7], "t"] = np.nan
    mod = smf.glm("y ~ x + trt", d, family=poisson, exposure=d["t"]).fit()
    np.testing.assert_allclose(predictions(mod)["estimate"], mod.fittedvalues)
    grid = predictions(mod, newdata=datagrid(model=mod, x=[-1, 1]))
    assert np.isfinite(grid["estimate"].to_numpy()).all()


def test_balanced_grid():
    mod = count_fits["glm exposure"]()
    out = predictions(mod, newdata="balanced")
    np.testing.assert_allclose(out["(exposure)"], dat["t"].mean())


def test_scalar_offset_ordered_model():
    d = dat.assign(k=pd.Categorical(np.digitize(dat["x"], [-0.5, 0.5]), ordered=True))
    mod = OrderedModel.from_formula("k ~ trt", d, distr="logit", offset=1.5)
    mod = mod.fit(disp=0, method="bfgs")
    out = predictions(mod).sort("group", "rowid")
    np.testing.assert_allclose(out["estimate"], np.asarray(mod.predict()).T.ravel())


def test_generalized_poisson_exposure():
    gp = GeneralizedPoisson.from_formula("y ~ x + trt", dat, p=1, **exposure)
    gp = gp.fit(disp=0)
    np.testing.assert_allclose(predictions(gp)["estimate"], gp.predict())


def test_offset_ignored_by_the_model():
    # statsmodels ignores these when fitting, and predict() does not take them
    mod = smf.ols("y ~ x", dat, offset=dat["off"]).fit()
    np.testing.assert_allclose(predictions(mod)["estimate"], mod.predict())
    mod = smf.logit("z ~ x", dat, exposure=dat["t"]).fit(disp=0)
    np.testing.assert_allclose(predictions(mod)["estimate"], mod.predict())


def test_plot_holds_offset_at_mean():
    d = dat.assign(pop=np.where(np.arange(len(dat)) % 3 == 0, 10.0, 20.0))
    mod = smf.glm("y ~ x", d, family=poisson, offset=np.log(d["pop"])).fit()
    grid = dt_on_condition(mod, "x")
    np.testing.assert_allclose(grid["(offset)"], np.log(d["pop"]).mean())


def test_data_column_named_offset_raises():
    d = dat.assign(**{"(offset)": 1})
    with pytest.raises(ValueError, match="marginaleffects uses"):
        predictions(smf.glm("y ~ x", d, family=poisson, offset=d["off"]).fit())


def test_gee_missing_rows():
    d = dat.assign(g=np.arange(len(dat)) // 10)
    d.loc[[2, 7], "x"] = np.nan
    mod = smf.gee(
        "y ~ x + trt", groups="g", data=d, family=poisson, offset=np.log(d["t"])
    ).fit()
    np.testing.assert_allclose(predictions(mod)["estimate"], mod.fittedvalues)


@pytest.mark.parametrize("column", ["t", "g"])
def test_gee_missing_rows_after_formula_rows(column):
    # GEE drops row 3 (formula) without recording it, then records row 150
    # (exposure or groups) by its position among the remaining rows.
    d = dat.assign(g=(np.arange(len(dat)) // 10).astype(float))
    d.loc[[3], "x"] = np.nan
    d.loc[[150], column] = np.nan
    mod = smf.gee(
        "y ~ x + trt", groups="g", data=d, family=poisson, exposure=d["t"]
    ).fit()
    np.testing.assert_allclose(predictions(mod)["estimate"], mod.fittedvalues)


def test_ordinal_gee_without_offset():
    # statsmodels stores an offset of zeros for OrdinalGEE. Its predictions
    # fail on main for another reason; its grid works.
    d = dat.assign(g=np.arange(len(dat)) // 10, k=np.digitize(dat["x"], [-0.5, 0.5]))
    mod = smf.ordinal_gee("k ~ trt", groups="g", data=d).fit()
    assert datagrid(model=mod).height == 1


def test_truncated_rows_keep_their_offset():
    # TruncatedLFPoisson drops the rows of y = 0 without recording them
    d = dat.assign(x=dat["x"].mask(dat.index % 17 == 0))
    assert (d["y"] == 0).any() and d["x"].isna().any()
    mod = TruncatedLFPoisson.from_formula(
        "y ~ x", d, truncation=0, offset=np.log(d["t"])
    ).fit(disp=0)
    p = predictions(mod)
    assert p.height == mod.model.endog.shape[0]
    np.testing.assert_allclose(p["estimate"], mod.predict(), rtol=1e-12)


def test_unmatched_offset_rows_raise():
    mod = count_fits["glm offset"]()
    # A dropped row that the data does not lack
    mod.model.data.missing_row_idx = [0]
    with pytest.raises(ValueError, match="could not match"):
        predictions(mod)


def test_newdata_with_missing_offset_raises():
    mod = count_fits["glm offset"]()
    for missing in [None, np.nan]:
        grid = pd.DataFrame(
            {"x": [0.0, 0.0], "trt": [0, 1], "(offset)": [0.0, missing]}
        )
        with pytest.raises(ValueError, match="no missing value"):
            predictions(mod, newdata=grid)
        with pytest.raises(ValueError, match="no missing value"):
            predictions(mod, newdata=pl.from_pandas(grid, nan_to_null=False))


def test_unit_exposure_kept():
    mod = smf.glm("y ~ x + trt", dat, family=poisson, exposure=np.ones(len(dat))).fit()
    one, two = (
        predictions(mod, newdata=datagrid(model=mod, x=[0.0], **{"(exposure)": e}))
        for e in (1, 2)
    )
    np.testing.assert_allclose(two["estimate"], 2 * one["estimate"])

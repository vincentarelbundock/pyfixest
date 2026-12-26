"""Predict from factor codes with the optional package XtX."""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd
from formulaic import ModelSpec
from formulaic.errors import DataMismatchWarning
from numpy.typing import NDArray

from pyfixest.estimation.formula import FORMULAIC_TRANSFORMS
from pyfixest.estimation.formula.formulaic_compat import (
    i_term_columns,
    rows_with_unseen_contrast_levels,
)

try:
    import XtX
except ImportError:
    XtX = None


def predict_structured(
    rhs_spec: ModelSpec,
    newdata: pd.DataFrame,
    *,
    context: Mapping[str, Any],
    coefnames: list[str],
    beta: NDArray[np.float64],
    vcov: NDArray[np.float64] | None,
) -> NDArray[np.float64] | None:
    """Return predictions, or their standard errors if `vcov` is given.

    Rows with missing values or unseen levels are `NaN`, as in `predict()`.
    Returns `None` if XtX is not installed, or if the design has no categorical
    factor or uses `i()`, so that the caller uses the dense design.
    """
    if XtX is None or not rhs_spec.factor_contrasts or i_term_columns(rhs_spec):
        return None
    context = FORMULAIC_TRANSFORMS | {**context}
    with warnings.catch_warnings():
        # Rows with unseen levels are set to NaN below.
        warnings.simplefilter("ignore", DataMismatchWarning)
        design = XtX.design_matrix(rhs_spec, newdata, context=context)
    if not design.structured:
        return None

    materializer = rhs_spec.get_materializer(newdata, context=context)
    for factor in rhs_spec.factor_contrasts:
        materializer._evaluate_factor(factor, rhs_spec, set())
    unseen = rows_with_unseen_contrast_levels(
        rhs_spec, newdata, materializer.factor_cache
    )

    rows = np.asarray(design.index)
    if list(design.columns) != coefnames:  # collinear columns were dropped
        design = design[:, [design.columns.index(name) for name in coefnames]]
    result = np.full(len(newdata), np.nan)
    result[rows] = (
        design @ beta if vcov is None else np.sqrt(XtX.quadratic_diagonal(design, vcov))
    )
    result[unseen] = np.nan
    return result

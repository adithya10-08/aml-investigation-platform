"""SHAP reason codes: which features pushed a transaction's risk score up."""

import numpy as np
import shap

from aml.features.descriptions import describe


def make_explainer(model):
    return shap.TreeExplainer(model)


def reason_codes(explainer, X: np.ndarray, feature_names: list[str], top_k: int = 5) -> list:
    """For each row, the top_k features with the largest positive SHAP contribution."""
    values = explainer.shap_values(X)
    if isinstance(values, list):  # older shap / sklearn RF: one array per class
        values = values[1]
    if values.ndim == 3:  # newer shap RF: (rows, features, classes)
        values = values[:, :, 1]
    out = []
    for row_vals, row_x in zip(values, X, strict=True):
        order = np.argsort(-row_vals)[:top_k]
        out.append([
            {"feature": feature_names[j], "description": describe(feature_names[j]),
             "value": round(float(row_x[j]), 4), "contribution": round(float(row_vals[j]), 4)}
            for j in order if row_vals[j] > 0
        ])
    return out

"""Normalize CatBoost multiclass predictions for sklearn pipelines."""

import numpy as np
from catboost import CatBoostClassifier


class FlatCatBoostClassifier(CatBoostClassifier):
    def predict(self, *args, **kwargs):
        result = super().predict(*args, **kwargs)
        if np.ndim(result) == 2 and result.shape[1] == 1:
            return result[:, 0]
        return result

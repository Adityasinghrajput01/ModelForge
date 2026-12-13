import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from modelforge.pipeline_generator import PipelineGenerator


@pytest.mark.parametrize("backend", ["xgboost", "lightgbm", "catboost"])
@pytest.mark.parametrize("classification", [True, False])
def test_boosting_pipeline(backend, classification):
    pytest.importorskip(backend)
    x = np.arange(120)
    y = np.array(["a", "b", "c"])[x % 3] if classification else x ** 2
    data = pd.DataFrame({"x": x, "group": x % 3, "target": y})
    kind = "classifier" if classification else "regressor"
    task = "classification" if classification else "regression"
    pipeline = PipelineGenerator().build(data, "target", f"{backend}_{kind}", task)
    pipeline = clone(pipeline).set_params(model__learning_rate=0.1)
    features = data.drop(columns="target")
    pipeline.fit(features, y)
    predictions = pipeline.predict(features)
    assert predictions.shape == y.shape
    if classification:
        assert set(predictions) == set(y)
        assert pipeline.predict_proba(features).shape == (120, 3)
    else:
        assert np.isfinite(predictions).all()

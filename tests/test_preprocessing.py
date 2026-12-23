"""Train-only preprocessing and missing-value checks."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocessing import NumericPreprocessor


def test_training_statistics_stay_frozen_and_impute_from_train():
    train = pd.DataFrame({"usage": [1.0, 2.0, 3.0, 4.0], "tenure": [1, 2, 3, 4]})
    preprocessor = NumericPreprocessor().fit(train)
    before = preprocessor.training_statistics()
    future = pd.DataFrame({"usage": [-1e9, np.nan, 1e9], "tenure": [100, 200, 300]})
    transformed = preprocessor.transform(future)
    pd.testing.assert_frame_equal(preprocessor.training_statistics(), before)
    assert np.isfinite(transformed.to_numpy()).all()
    expected = (before.loc[0, "train_median"] - before.loc[0, "train_mean"]) / before.loc[0, "train_scale"]
    assert transformed.iloc[1]["usage"] == expected


def test_constant_training_feature_has_unit_scale():
    preprocessor = NumericPreprocessor().fit(pd.DataFrame({"constant": [2, 2, 2]}))
    assert preprocessor.training_statistics().iloc[0]["train_scale"] == 1
    assert preprocessor.transform(pd.DataFrame({"constant": [2]})).iloc[0, 0] == 0


def test_unfitted_transform_fails_explicitly():
    try:
        NumericPreprocessor().transform(pd.DataFrame({"usage": [1]}))
    except RuntimeError:
        pass
    else:
        raise AssertionError("Unfitted transform did not fail")

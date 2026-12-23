"""Train-only numeric preprocessing for chronological customer-month data."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd


class NumericPreprocessor:
    """Learn medians, centers, and scales on training months only."""

    def __init__(self) -> None:
        self.medians_: pd.Series | None = None
        self.means_: pd.Series | None = None
        self.scales_: pd.Series | None = None

    def fit(self, features: pd.DataFrame) -> Self:
        numeric = features.apply(pd.to_numeric, errors="coerce")
        self.medians_ = numeric.median()
        completed = numeric.fillna(self.medians_)
        self.means_ = completed.mean()
        scales = completed.std(ddof=0)
        self.scales_ = scales.mask(np.isclose(scales, 0), 1.0)
        return self

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        if self.medians_ is None or self.means_ is None or self.scales_ is None:
            raise RuntimeError("NumericPreprocessor must be fitted before transform")
        missing = set(self.medians_.index).difference(features.columns)
        if missing:
            raise ValueError(f"Missing fitted features: {sorted(missing)}")
        numeric = features[self.medians_.index].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(self.medians_)
        return (numeric - self.means_) / self.scales_

    def training_statistics(self) -> pd.DataFrame:
        """Expose fitted values for inspection and leakage checks."""
        if self.medians_ is None or self.means_ is None or self.scales_ is None:
            raise RuntimeError("NumericPreprocessor must be fitted before inspection")
        return pd.DataFrame(
            {
                "feature": self.medians_.index,
                "train_median": self.medians_.to_numpy(),
                "train_mean": self.means_.to_numpy(),
                "train_scale": self.scales_.to_numpy(),
            }
        )

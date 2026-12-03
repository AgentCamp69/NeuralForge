"""Feature normalization fitted exclusively on training data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float32]


@dataclass(slots=True)
class StandardNormalizer:
    """Standardize features to zero mean and unit variance."""

    mean_: FloatArray | None = None
    scale_: FloatArray | None = None

    def fit(self, features: NDArray[np.generic]) -> StandardNormalizer:
        x = np.asarray(features, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] == 0:
            raise ValueError("features must be a non-empty 2D array")
        if not np.isfinite(x).all():
            raise ValueError("features contain missing or infinite values")
        self.mean_ = np.mean(x, axis=0, dtype=np.float64).astype(np.float32)
        scale = np.std(x, axis=0, dtype=np.float64).astype(np.float32)
        self.scale_ = np.where(scale < 1e-7, 1.0, scale).astype(np.float32)
        return self

    def transform(
        self, features: NDArray[np.generic], *, copy: bool = True
    ) -> FloatArray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("normalizer has not been fitted")
        x = np.array(features, dtype=np.float32, copy=copy) if copy else np.asarray(features)
        if x.dtype != np.float32:
            if not copy:
                raise TypeError("in-place normalization requires float32 features")
            x = x.astype(np.float32)
        if x.ndim != 2 or x.shape[1] != self.mean_.shape[0]:
            raise ValueError("features do not match the fitted normalizer shape")
        if not copy and not x.flags.writeable:
            raise ValueError("features must be writeable for in-place normalization")
        x -= self.mean_
        x /= self.scale_
        return x

    def fit_transform(self, features: NDArray[np.generic]) -> FloatArray:
        return self.fit(features).transform(features)

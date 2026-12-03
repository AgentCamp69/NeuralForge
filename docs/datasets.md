# Datasets

## Built-in datasets

All built-in datasets come from scikit-learn or are generated locally; no
network access is required.

| Name | Task | Samples | Features | Notes |
| --- | --- | --- | --- | --- |
| `iris` | classification | 150 | 4 | 3 classes |
| `moons` | classification | 500 (configurable) | 2 | Two interleaving half-moons, `noise=0.2` |
| `diabetes` | regression | 442 | 10 | Continuous target |

```python
from neuralforge.data import load_builtin

iris = load_builtin("iris", seed=42, normalize=True)
moons = load_builtin("moons", seed=42, samples=800)
diabetes = load_builtin("diabetes", seed=42)
```

## CSV datasets

`load_csv` expects a header row, at least one numeric feature column, and a
target column.

```csv
width,height,species
3.5,1.4,setosa
3.0,1.4,setosa
3.2,1.5,versicolor
```

```python
from neuralforge.data import load_csv

data = load_csv("flowers.csv", target_column="species", task="auto", seed=42)
```

- `target_column` accepts a column name or an index (`-1` is the last column).
- `task="auto"` treats string or integer-like targets with at most 50 unique
  values as classification and everything else as regression. Pass
  `task="classification"` or `task="regression"` to override the guess.
- Feature columns must be numeric. Non-numeric feature columns raise a clear
  error rather than being silently dropped.
- Missing or infinite values are rejected.

## Splitting

```python
from neuralforge.data import split_dataset

bundle = split_dataset(
    features, labels,
    task="classification",
    validation_size=0.2,
    test_size=0.2,
    seed=42,
)
```

Splits are deterministic for a given seed. Classification splits are stratified
whenever each class has at least two samples and the split sizes allow it;
otherwise the data is split without stratification instead of failing.

## Normalization

`normalize_dataset` fits a `StandardNormalizer` on the **training split only**
and applies it to all three splits. By default it normalizes the existing
arrays in place, which avoids allocating three additional full-size copies.

```python
from neuralforge.data import normalize_dataset

normalized = normalize_dataset(bundle, copy=False)  # in place
normalized = normalize_dataset(bundle, copy=True)   # source left untouched
```

The fitted normalizer is stored on the bundle as `bundle.normalizer`, so a
loaded checkpoint can apply exactly the same transformation to new data.

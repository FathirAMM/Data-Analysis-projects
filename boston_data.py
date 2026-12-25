"""Drop-in replacement for sklearn's removed load_boston().

scikit-learn removed `datasets.load_boston()` in version 1.2, so the Boston
notebook stopped working. This loads the same 506 x 13 data from the original
CMU StatLib copy (the source scikit-learn's removal notice points to), saves it
next to this file as boston.csv, and returns the same kind of object
(`data`, `target`, `feature_names`, `DESCR`, `filename`, `data_module`).

Note: scikit-learn removed the dataset partly because the `B` column was built
from the share of Black residents per town. Keep that in mind when you
interpret the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SOURCE_URL = "http://lib.stat.cmu.edu/datasets/boston"
CACHE = Path(__file__).with_name("boston.csv")
FEATURES = ["CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS", "RAD", "TAX", "PTRATIO", "B", "LSTAT"]
DESCR = (
    "Boston house prices (Harrison & Rubinfeld, 1978): 506 towns, 13 features, "
    "target MEDV = median home value in $1000s. Loaded from the CMU StatLib copy."
)


class Bunch(dict):
    """Dict whose keys can also be read as attributes, like sklearn.utils.Bunch."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc


def parse_statlib(raw: pd.DataFrame):
    """The StatLib file splits each record over two lines: 11 values, then 3."""
    values = raw.values
    data = np.hstack([values[::2, :], values[1::2, :2]])
    target = values[1::2, 2]
    return data.astype(float), target.astype(float)


def load_boston(cache: Path = CACHE, url: str = SOURCE_URL) -> Bunch:
    if cache.exists():
        df = pd.read_csv(cache)
        data, target = df[FEATURES].to_numpy(float), df["MEDV"].to_numpy(float)
    else:
        raw = pd.read_csv(url, sep=r"\s+", skiprows=22, header=None)
        data, target = parse_statlib(raw)
        out = pd.DataFrame(data, columns=FEATURES)
        out["MEDV"] = target
        out.to_csv(cache, index=False)
    return Bunch(
        data=data,
        target=target,
        feature_names=np.array(FEATURES),
        DESCR=DESCR,
        filename=str(cache),
        data_module="boston_data",
    )

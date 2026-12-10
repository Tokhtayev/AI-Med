"""Load only the documented educational sources. Legacy CSVs are excluded."""

import hashlib
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer

from aimed.catalog import MODULES


@dataclass
class Dataset:
    frame: pd.DataFrame
    features: list[str]
    categorical: list[str]
    provenance: dict


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _check_source(path, filename):
    if path.name != filename or not path.is_file():
        raise ValueError(f"Expected official source file {filename}: {path}")


def _validate(frame, module):
    for feature in module.features:
        column = pd.to_numeric(frame[feature.key], errors="raise")
        if np.isinf(column).any():
            raise ValueError(f"Infinite feature values in {feature.key}.")
        if feature.options:
            allowed = [value for value, _ in feature.options]
            if not column.dropna().isin(allowed).all():
                raise ValueError(f"Unexpected category in {feature.key}.")
        frame[feature.key] = column
    return frame


def _breast():
    data = load_breast_cancer(as_frame=True)
    frame = data.data.copy()
    # scikit-learn indexes malignant as 0. Use malignant as the positive class.
    frame["target"] = data.target.eq(0).astype(int)
    source = files("sklearn.datasets.data").joinpath("breast_cancer.csv")
    provenance = {
        "release": "Wisconsin Diagnostic Breast Cancer, distributed with scikit-learn",
        "files": {source.name: sha256(source)},
        "citation": "Wolberg, Street, and Mangasarian; UCI DOI 10.24432/C5DW2B",
        "terms": "UCI lists CC BY 4.0. Raw rows are loaded from the scikit-learn distribution.",
    }
    return Dataset(frame, list(map(str, data.feature_names)), [], provenance)


def _diabetes(path):
    if path.name not in {"cdc_diabetes.csv", "diabetes_binary_health_indicators_BRFSS2015.csv"}:
        raise ValueError("Expected official source file cdc_diabetes.csv or the full binary BRFSS CSV.")
    module = MODULES["diabetes"]
    fields = module.columns + ["Diabetes_binary"]
    frame = pd.read_csv(path, usecols=fields).rename(columns={"Diabetes_binary": "target"})
    if len(frame) != 253_680 or frame["target"].value_counts().to_dict() != {0: 218_334, 1: 35_346}:
        raise ValueError("Expected the full, original-distribution binary BRFSS 2015 UCI release.")
    return _validate(frame, module)


def _heart(path):
    _check_source(path, "processed.cleveland.data")
    module = MODULES["heart"]
    frame = pd.read_csv(path, names=module.columns + ["target"], header=None, na_values="?")
    if len(frame) != 303 or frame["target"].value_counts().to_dict() != {0: 164, 1: 55, 2: 36, 3: 35, 4: 13}:
        raise ValueError("Expected the official 303-record Cleveland file and original severity codes.")
    frame["target"] = frame["target"].gt(0).astype(int)
    return _validate(frame, module)


def _nhanes(directory):
    module = MODULES["obesity"]
    cycles = []
    sources = []
    older = [directory / f"{stem}_I.XPT" for stem in ("DEMO", "BMX", "PAQ")]
    if any(path.is_file() for path in older) and not all(path.is_file() for path in older):
        raise ValueError("Supply all three 2015–2016 files or use the 2017–2018 cycle alone.")
    cycle_specs = [("J", "2017–2018", 10, (9254, 8704, 5856))]
    if all(path.is_file() for path in older):
        cycle_specs.insert(0, ("I", "2015–2016", 9, None))
    for suffix, year, code, expected_sizes in cycle_specs:
        def read(stem, columns):
            path = directory / f"{stem}_{suffix}.XPT"
            _check_source(path, path.name)
            sources.append(path)
            return pd.read_sas(path, format="xport").loc[:, ["SEQN", *columns]]

        demo = read("DEMO", ["RIDAGEYR", "RIAGENDR", "RIDEXPRG", "SDMVSTRA", "SDDSRVYR"])
        measures = read("BMX", ["BMXBMI"])
        activity = read("PAQ", ["PAQ605", "PAQ620", "PAQ650"])
        sizes = (len(demo), len(measures), len(activity))
        if not demo["SDDSRVYR"].eq(code).all() or (expected_sizes and sizes != expected_sizes):
            raise ValueError(f"Unexpected NHANES cycle code or source row counts for {year}.")
        if any(data["SEQN"].isna().any() or not data["SEQN"].isin(demo["SEQN"]).all()
               for data in (demo, measures, activity)):
            raise ValueError(f"Invalid NHANES participant linkage for {year}.")
        joined = demo.merge(measures, on="SEQN", validate="one_to_one").merge(
            activity, on="SEQN", how="left", validate="one_to_one"
        )
        valid = joined["RIDAGEYR"].ge(20) & joined["RIDEXPRG"].ne(1) & joined["BMXBMI"].gt(0)
        cohort = joined.loc[valid, module.columns].copy()
        for field in ("PAQ605", "PAQ620", "PAQ650"):
            if not activity[field].dropna().isin([1, 2, 7, 9]).all():
                raise ValueError(f"Unexpected NHANES activity code in {field}.")
            cohort[field] = joined.loc[valid, field].map({1: 1, 2: 0, 7: np.nan, 9: np.nan})
        cohort["target"] = joined.loc[valid, "BMXBMI"].ge(30).astype(int)
        cohort["cycle"] = year
        cohort["stratum"] = joined.loc[valid, "SDMVSTRA"].astype(int)
        cycles.append(cohort)
    return _validate(pd.concat(cycles, ignore_index=True), module), sources


def load_dataset(key, source: Path | None = None, terms_reviewed=False):
    if key == "breast":
        return _breast()
    if source is None or not terms_reviewed:
        raise ValueError("Confirm the publisher's terms and supply the official source before training.")
    module = MODULES[key]
    if key == "obesity":
        frame, files_used = _nhanes(source)
        years = ", ".join(frame["cycle"].unique())
        release = f"CDC NHANES public-use {years}, DEMO/BMX/PAQ"
        terms = "NCHS NHANES public-use data restrictions apply. No participant rows in the release."
    else:
        frame = _diabetes(source) if key == "diabetes" else _heart(source)
        files_used = [source]
        release = "UCI BRFSS 2015 binary, full distribution" if key == "diabetes" else "UCI processed Cleveland"
        terms = "UCI lists CC BY 4.0. Attribution in docs/DATASETS.md."
    provenance = {
        "release": release,
        "publisher_url": module.source,
        "files": {path.name: sha256(path) for path in files_used},
        "terms": terms,
    }
    categorical = [feature.key for feature in module.features if feature.options]
    return Dataset(frame, module.columns, categorical, provenance)

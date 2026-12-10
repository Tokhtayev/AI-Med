"""Build one reviewable release from its documented source."""

import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import joblib
import pandas as pd
import sklearn

from aimed.catalog import MODULES
from aimed.datasets import load_dataset, sha256
from aimed.learning import evaluate
from aimed.releases import ROOT, release_files


def explore(dataset, indices):
    # Data exploration focuses on the training partition to protect the holdout.
    frame = dataset.frame.iloc[indices]
    summary = {}
    for column in dataset.features:
        stats = {}
        for label in (0, 1):
            group = frame.loc[frame["target"].eq(label), column]
            stats[str(label)] = {"missing": int(group.isna().sum()), "count": int(group.size)}
            if column in dataset.categorical:
                stats[str(label)]["categories"] = {str(int(key)): int(count) for key, count in group.value_counts().items()}
            else:
                values = group.dropna()
                if len(values):
                    stats[str(label)]["quantiles"] = [float(value) for value in values.quantile([0, .25, .5, .75, 1])]
        summary[column] = stats
    return summary


def build_release(key, source=None, terms_reviewed=False, root=ROOT):
    dataset = load_dataset(key, source, terms_reviewed)
    pipeline, report, train, test = evaluate(dataset, tune_threshold=key != "breast")
    # Preserve the existing breast examples. The other releases contain aggregates only.
    demos = []
    if key == "breast":
        test_frame = dataset.frame.iloc[test]
        for _, rows in test_frame.groupby("target"):
            demos.extend(rows.sort_index().dropna(subset=dataset.features).head(2)[dataset.features].to_dict("records"))
        # Do not expose the reference outcome in the selector order or artifact.
        demos = sorted(demos, key=lambda values: tuple(values.values()))
    defaults = {}
    if key == "heart":
        training = dataset.frame.iloc[train]
        for column in dataset.features:
            defaults[column] = float(training[column].mode().iloc[0] if column in dataset.categorical
                                     else training[column].median())
    metadata, artifact = release_files(key, root)
    metadata.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=metadata.parent) as directory:
        temp = Path(directory)
        model_file = temp / artifact.name
        joblib.dump(pipeline, model_file, compress=3)
        result = {
            "format": 1, "module": key, "scikit_learn": sklearn.__version__, "pandas": pd.__version__,
            "artifact_sha256": sha256(model_file), "data": dataset.provenance, "features": dataset.features,
            "report": report, "exploration": explore(dataset, train), "demos": demos, "defaults": defaults,
        }
        report_file = temp / metadata.name
        report_file.write_text(json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
        model_file.replace(artifact)
        report_file.replace(metadata)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", choices=MODULES)
    parser.add_argument("--source", type=Path, help="Official raw file, or NHANES directory.")
    parser.add_argument("--terms-reviewed", action="store_true",
                        help="Confirm you retrieved the source from its publisher and reviewed its usage terms.")
    args = parser.parse_args()
    try:
        release = build_release(args.module, args.source, args.terms_reviewed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = release["report"]
    print(json.dumps({key: report[key] for key in ("winner", "train_size", "test_size", "holdout", "confusion")}, indent=2))


if __name__ == "__main__":
    main()

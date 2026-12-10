
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from aimed.catalog import MODULES
from aimed.dashboard import adult_bmi
from aimed.datasets import Dataset, load_dataset, sha256
from aimed.learning import build_pipeline, evaluate, f1_threshold, partitions
from aimed.releases import ROOT, load_pipeline, predict_class, read_release


def test_breast_source_and_label_mapping():
    data = load_dataset("breast")
    assert len(data.features) == 30
    assert data.frame.target.value_counts().to_dict() == {0: 357, 1: 212}
    assert not set(data.features).intersection({"id", "target"})


def test_holdout_disjoint_and_imputer_fit_only_on_training_rows():
    data = load_dataset("breast")
    train, test, groups, strategy = partitions(data)
    assert not set(train).intersection(test)
    assert len(train) + len(test) == len(data.frame)
    assert groups is None and strategy == "stratified"
    x_train = data.frame.iloc[train][data.features]
    pipeline = build_pipeline(LogisticRegression(), data.features, []).fit(
        x_train, data.frame.iloc[train].target
    )
    imputer = pipeline.named_steps["preprocess"].named_transformers_["numeric"].named_steps["impute"]
    np.testing.assert_allclose(imputer.statistics_, x_train.median().to_numpy())
    assert not np.allclose(imputer.statistics_, data.frame[data.features].median().to_numpy())


def test_repeated_feature_profiles_share_a_partition():
    data = load_dataset("breast")
    data.frame = pd.concat([data.frame, data.frame.iloc[:80]], ignore_index=True)
    train, test, _, strategy = partitions(data)
    keys = pd.util.hash_pandas_object(data.frame[data.features], index=False)
    assert strategy == "grouped"
    assert set(keys.iloc[train]).isdisjoint(keys.iloc[test])


def test_nhanes_cycle_split_and_target_measurement_exclusion():
    data = load_dataset("breast")
    frame = data.frame.assign(cycle=np.where(np.arange(len(data.frame)) % 2, "2015–2016", "2017–2018"), stratum=1)
    temporal = Dataset(frame, data.features, [], {})
    train, test, _, strategy = partitions(temporal)
    assert strategy == "nhanes"
    assert set(frame.cycle.iloc[train]) == {"2015–2016"}
    assert set(frame.cycle.iloc[test]) == {"2017–2018"}
    assert set(MODULES["obesity"].columns).isdisjoint({"BMXBMI", "BMXWT", "BMXHT", "target", "SEQN"})


def test_single_nhanes_cycle_holds_out_whole_strata():
    data = load_dataset("breast")
    data.frame = data.frame.assign(cycle="2017–2018", stratum=np.arange(len(data.frame)) % 15)
    train, holdout, training_groups, strategy = partitions(data)
    assert strategy == "nhanes_strata"
    assert set(training_groups).isdisjoint(data.frame.stratum.iloc[holdout])
    assert len(train) + len(holdout) == len(data.frame)


def test_f1_threshold_uses_best_observed_training_score():
    assert f1_threshold([0, 0, 1, 1], [0.05, 0.15, 0.25, 0.4]) == 0.25


@pytest.mark.parametrize("module", ["diabetes", "heart", "obesity"])
def test_aggregate_releases_have_no_participant_rows(module):
    release = read_release(module)
    assert not release["demos"]
    assert release["features"] == MODULES[module].columns
    assert set(release["features"]).isdisjoint({"ID", "SEQN", "SDMVSTRA", "SDMVPSU"})
    report = release["report"]
    assert 0 < report["threshold"] < 1
    assert sum(map(sum, report["confusion"])) == report["test_size"]


@pytest.mark.parametrize("key,legacy", [
    ("diabetes", "diabetes.csv"), ("heart", "heart.csv"), ("obesity", "diabetes.csv"),
])
def test_legacy_files_are_not_training_sources(key, legacy):
    with pytest.raises(ValueError, match="official source"):
        load_dataset(key, ROOT / "data" / legacy)
    if key != "obesity":
        with pytest.raises(ValueError, match="Expected official source file"):
            load_dataset(key, ROOT / "data" / legacy, terms_reviewed=True)


def test_breast_release_matches_fresh_holdout_evaluation():
    release = read_release("breast")
    data = load_dataset("breast")
    selected, fresh, train, test = evaluate(data)
    assert release["data"] == data.provenance
    assert release["report"]["winner"] == fresh["winner"] == "logistic"
    assert release["report"]["holdout"] == pytest.approx(fresh["holdout"])
    assert release["report"]["confusion"] == fresh["confusion"] == [[71, 1], [3, 39]]
    restored = load_pipeline("breast", release["artifact_sha256"])
    x_test = data.frame.iloc[test][data.features]
    np.testing.assert_allclose(restored.predict_proba(x_test), selected.predict_proba(x_test))
    assert predict_class(restored, release["demos"][0], data.features) in {0, 1}


def test_release_rejects_mismatched_artifact(tmp_path):
    source = ROOT / "artifacts" / "breast"
    destination = tmp_path / "artifacts" / "breast"
    destination.mkdir(parents=True)
    (destination / "release.json").write_bytes((source / "release.json").read_bytes())
    (destination / "pipeline.joblib").write_bytes(b"wrong artifact")
    with pytest.raises(ValueError, match="does not match"):
        read_release("breast", tmp_path)


@pytest.mark.parametrize("weight, expected", [(73.9, 0), (74, 1), (100, 2), (120, 3)])
def test_bmi_thresholds(weight, expected):
    assert adult_bmi(200, weight)[1] == expected


def test_invalid_bmi_rejected():
    with pytest.raises(ValueError):
        adult_bmi(0, 70)


def test_original_files_remain_byte_exact():
    expected = {
        "diabetes.csv": "7affc7fd8c90d31228aa05469712b3bf480895e7a7f3373f3b157af329e10c6a",
        "heart.csv": "2ce8c02c9f96687c5fe94a33cc820e11846c73e4fc958599673b9047278f1a5a",
    }
    assert {name: sha256(ROOT / "data" / name) for name in expected} == expected

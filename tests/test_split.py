from datasets import Dataset

from slm_text2sql.data.split import load_manifest, save_manifest, splits_from_manifest

DS = Dataset.from_dict({"id": [10, 20, 30, 40], "sql": ["a", "b", "c", "d"]})


def test_manifest_round_trip_rebuilds_same_splits(tmp_path):
    splits = {"train": DS.select([3, 0]), "test": DS.select([2])}
    path = tmp_path / "ids.json"
    save_manifest(splits, path)

    rebuilt = splits_from_manifest(DS, load_manifest(path))

    assert rebuilt["train"]["id"] == [40, 10]  # same rows, same order
    assert rebuilt["test"]["id"] == [30]


def test_manifest_ignores_row_order_of_source():
    shuffled_source = DS.select([2, 0, 3, 1])
    rebuilt = splits_from_manifest(shuffled_source, {"train": [20, 40]})
    assert rebuilt["train"]["sql"] == ["b", "d"]

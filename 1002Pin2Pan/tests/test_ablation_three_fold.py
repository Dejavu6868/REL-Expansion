"""Three-fold table of the inference ablation."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import ablation_three_fold as ab  # noqa: E402
from sga_three_fold import KEEP, strict8_miou  # noqa: E402


def write_run(runs, arm, inference, fold, miou, checkpoint="c", **changes):
    folder = runs / "{}_{}_fold{}".format(arm, inference, fold)
    folder.mkdir(parents=True)
    report = {"status": "COMPLETED", "pipeline": inference, "fold": fold, "rotation_pitch_roll_yaw_deg": [0, 0, 0],
              "mIoU_13_nonblack_percent": miou, "pixel_accuracy_nonblack_percent": miou + 20,
              "mIoU_13_percent": None if inference == "smmfv2" else miou - 1,
              "checkpoint": {"sha256": "{}{}{}".format(checkpoint, arm, fold)}}
    report.update(changes)
    (folder / "metrics.json").write_text(json.dumps(report))
    confusion = np.zeros((6, 13, 13), dtype=np.int64)
    confusion[0, KEEP, KEEP] = 10 * fold
    confusion[1, KEEP[0], KEEP[1]] = 10 * fold  # one wrong class pair
    confusion[2, 0, KEEP[0]] = 99  # ground truth outside the 8 classes is ignored
    np.save(folder / "elevation_band_confusion_8pred_nonblack.npy", confusion)
    return confusion


def test_table_is_the_plain_mean_over_folds(tmp_path):
    runs = tmp_path / "runs"
    for arm, base in (("rel", 60.0), ("relplus", 61.0)):
        for offset, inference in enumerate(ab.INFERENCES):
            for fold in (1, 2, 3):
                confusion = write_run(runs, arm, inference, fold, base + offset + fold)
    assert ab.main(["--runs", str(runs), "--arms", "rel", "relplus", "--output", str(tmp_path / "out")]) == 0
    rows = list(csv.reader(open(tmp_path / "out" / "ablation.csv")))
    assert rows[0] == ["arm", "inference", "metric", "fold 1", "fold 2", "fold 3", "mean"]
    table = {tuple(row[:3]): [float(value) for value in row[3:]] for row in rows[1:]}
    assert table["relplus", "smmf", "mIoU_13"] == [63.0, 64.0, 65.0, 64.0]
    assert table["rel", "sliding", "mIoU_13_all_pixels"] == [60.0, 61.0, 62.0, 61.0]
    assert ("rel", "smmfv2", "mIoU_13_all_pixels") not in table and ("rel", "smmfv2", "mIoU_13") in table
    assert table["rel", "smmf", "mIoU_8_strict"][3] == pytest.approx(strict8_miou(confusion.sum(0)), abs=1e-3)
    assert len(table) == 2 * (3 * 4 - 1)


def test_refuses_mixed_checkpoints_rotations_and_other_pipelines(tmp_path):
    for case, changes in (("pipeline", {"pipeline": "whole"}), ("rotation", {"rotation_pitch_roll_yaw_deg": [0, 5, 0]}),
                          ("smoke", {"status": "SMOKE"})):
        runs = tmp_path / case
        for inference in ab.INFERENCES:
            write_run(runs, "rel", inference, 1, 60.0, **(changes if inference == "smmf" else {}))
        with pytest.raises(ValueError):
            ab.summarise(runs, ["rel"], ab.INFERENCES, [1])
    runs = tmp_path / "checkpoint"
    for inference in ab.INFERENCES:
        write_run(runs, "rel", inference, 1, 60.0, checkpoint=inference)
    with pytest.raises(ValueError, match="share one checkpoint"):
        ab.summarise(runs, ["rel"], ab.INFERENCES, [1])

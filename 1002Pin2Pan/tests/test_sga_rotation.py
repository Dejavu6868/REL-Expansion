"""The 16-situation rotation test: rotation maps, rotated X caches, the eval's guards and the three-fold summary."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_supervised_pano_cache as bc  # noqa: E402
import cross_projection as cp  # noqa: E402
import eval_smmf_gate as eg  # noqa: E402
import relplus_variant as rv  # noqa: E402
import sga_rotation as sga  # noqa: E402
import sga_three_fold as stf  # noqa: E402
import train_supervised_pano as tsp  # noqa: E402
from test_supervised_pano import SIZE, fake_stanford, restore_v2_1  # noqa: E402,F401

# Table 2 of the REL paper, REL row (fold 1), in sga.SITUATIONS order; Table 3 gives 65.380 / 1.607 / 3.974.
REL_TABLE2 = [67.367, 67.010, 67.223, 67.145, 65.391, 65.138, 65.490, 65.179,
              65.251, 65.285, 65.475, 65.019, 63.835, 63.595, 64.286, 63.393]


def test_sixteen_situations_and_identity():
    assert len(sga.SITUATIONS) == 16 and sga.SITUATIONS[0] == (0, 0, 0) and sga.SITUATIONS[5] == (0, 5, 90)
    assert sga.situation_name((5, 0, 270)) == "b5_g0_a270"
    with pytest.raises(ValueError):
        sga.check_situation((0, 0, 45))
    image = np.random.default_rng(0).integers(0, 255, (64, 128, 3), dtype=np.uint8)
    assert sga.source_map(64, 128, (0, 0, 180)) is None
    assert np.array_equal(sga.rotate(image, (0, 0, 0), None, cv2.INTER_LINEAR), image)
    assert np.array_equal(sga.rotate(image, (0, 0, 90), None, cv2.INTER_LINEAR), np.roll(image, -32, axis=1))


@pytest.mark.parametrize("rotation", [(5, 0, 0), (0, 5, 0), (5, 5, 270)])
def test_rotated_image_shows_the_scene_along_the_rotated_ray(rotation):
    height, width = 256, 512
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    rays = cp.erp_directions(height, width)
    scene = (127 + 100 * rays @ axis).astype(np.float32)  # smooth function of the ray
    rotated = sga.rotate(scene, rotation, sga.source_map(height, width, rotation), cv2.INTER_LINEAR)
    expected = 127 + 100 * (rays @ sga.rotation_matrix(*rotation).T) @ axis
    assert np.abs(rotated - expected).max() < 1.0  # under one pixel of the scene's gradient (1.2 per pixel)
    assert np.abs(rotated - scene).max() > 5  # and it is not the identity


def test_tilt_then_yaw_equals_the_combined_situation():
    labels = np.random.default_rng(1).integers(0, 13, (64, 128), dtype=np.uint8)
    yawed = sga.rotate(labels, (0, 0, 90), None, cv2.INTER_NEAREST)
    both = sga.rotate(yawed, (5, 0, 0), sga.source_map(64, 128, (5, 0, 0)), cv2.INTER_NEAREST)
    direct = sga.rotate(labels, (5, 0, 90), sga.source_map(64, 128, (5, 0, 90)), cv2.INTER_NEAREST)
    assert (both != direct).mean() < 0.01  # equal up to rounding ties
    assert set(np.unique(direct)) <= set(np.unique(labels))  # nearest: no new label values


def test_rotated_cache_encodes_the_rotated_depth_of_the_test_split(tmp_path, monkeypatch, restore_v2_1):  # noqa: F811
    monkeypatch.setattr(bc, "SIZE", SIZE)
    names = ["area_1/a", "area_5a/b"]
    stanford, data, raw = fake_stanford(tmp_path, names)
    out = tmp_path / "cache"
    assert bc.main(["--stanford-root", str(stanford), "--data-root", str(data), "--output", str(out),
                    "--workers", "1", "--splits", "test", "--rotation", "5", "0", "90"]) == 0
    assert rv.read_marker(out)["rotation"] == [5, 0, 90]
    assert [p.name for p in (out / "X").rglob("*.png")] == ["b_hha.png"]  # the train panorama is not written
    turned = sga.rotate(raw, (5, 0, 90), sga.source_map(*SIZE, (5, 0, 90)), cv2.INTER_NEAREST)
    expected = rv.get_rel_banded_metric(cp.decode_erp_depth(turned), variant="v3_1new")
    assert np.array_equal(cv2.imread(str(out / "X" / "area_5a" / "b_hha.png"), cv2.COLOR_BGR2RGB), expected)
    assert not np.array_equal(expected, rv.get_rel_banded_metric(cp.decode_erp_depth(raw), variant="v3_1new"))

    with pytest.raises(ValueError, match="rotated test cache"):
        tsp.check_x_root(out / "X", "v3_1new")
    with pytest.raises(SystemExit):  # --check-against is for unrotated caches
        bc.main(["--stanford-root", str(stanford), "--data-root", str(data), "--output", str(tmp_path / "c2"),
                 "--rotation", "5", "0", "0", "--check-against", str(out / "X")])


def test_check_against_tells_generators_apart(tmp_path, monkeypatch, restore_v2_1):  # noqa: F811
    monkeypatch.setattr(bc, "SIZE", SIZE)
    stanford, data, _ = fake_stanford(tmp_path, ["area_1/a", "area_5a/b"])
    common = ["--stanford-root", str(stanford), "--data-root", str(data), "--workers", "1"]
    assert bc.main(common + ["--output", str(tmp_path / "plus")]) == 0
    assert bc.main(common + ["--output", str(tmp_path / "plus2"), "--check-against", str(tmp_path / "plus" / "X")]) == 0
    rv.apply_variant("v2_1")
    with pytest.raises(ValueError, match="another generator"):
        bc.main(common + ["--output", str(tmp_path / "rel"), "--x-variant", "rel",
                          "--check-against", str(tmp_path / "plus" / "X")])
    assert rv.read_marker(tmp_path / "rel")["variant"] == "rel"


def test_eval_needs_an_x_cache_of_the_same_rotation(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    (cache / "X").mkdir(parents=True)
    (cache / rv.MARKER_NAME).write_text(json.dumps({"variant": "rel", "rotation": [5, 0, 0]}))
    base = ["eval_smmf_gate.py", "--smmf-root", str(tmp_path), "--data-root", str(tmp_path),
            "--checkpoint", str(tmp_path / "m.pth"), "--output", str(tmp_path / "e")]
    for extra in (["--x-root", str(cache / "X")],                      # rotated cache, unrotated eval
                  ["--rotation", "5", "0", "0"],                       # rotated eval, default rle folder
                  ["--x-root", str(cache / "X"), "--rotation", "0", "5", "0"]):
        monkeypatch.setattr(sys, "argv", base + extra)
        with pytest.raises(SystemExit):
            eg.main()
    assert eg.data_setting(tmp_path, fold=3)["eval_source"] == str(tmp_path / "fold3_test.txt")
    assert eg.data_setting(tmp_path)["eval_source"] == str(tmp_path / "fold1_test.txt")


def write_run(runs, arm, fold, rotation, miou):
    folder = runs / "{}_fold{}_{}".format(arm, fold, sga.situation_name(rotation))
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps({
        "status": "COMPLETED", "pipeline": "smmf", "fold": fold, "rotation_pitch_roll_yaw_deg": list(rotation),
        "mIoU_13_percent": miou, "pixel_accuracy_percent": 90.0, "checkpoint": {"sha256": "c{}".format(fold)},
        "panoramas": 3}))
    confusion = np.zeros((6, 13, 13), dtype=np.int64)
    confusion[0] = np.eye(13, dtype=np.int64) * 10
    confusion[0, 3, 0] = 10  # ceiling predicted as a dropped class: counts against ceiling
    confusion[0, 0, 3] = 99  # dropped-class ground truth: ignored
    np.save(folder / "elevation_band_confusion_8pred.npy", confusion)


def test_summary_takes_statistics_inside_each_fold_then_averages(tmp_path):
    runs = tmp_path / "runs"
    for rotation, miou in zip(sga.SITUATIONS, REL_TABLE2):
        write_run(runs, "rel", 1, rotation, miou)
        write_run(runs, "rel", 2, rotation, miou - 6.0)  # a harder fold with the same spread
    assert stf.main(["--runs", str(runs), "--arms", "rel", "--folds", "1", "2", "--output", str(tmp_path / "o")]) == 0
    rows = {(r[0], r[1], r[2]): [float(v) for v in r[3:]]
            for r in (line.split(",") for line in (tmp_path / "o" / "summary.csv").read_text().splitlines()[1:])}
    assert rows[("rel", "mIoU_13", "fold 1")] == [65.380, 1.607, 3.974]  # the REL paper's Table 3
    assert rows[("rel", "mIoU_13", "mean of folds 1 2")] == [62.380, 1.607, 3.974]  # no fold gap in the variance
    assert rows[("rel", "mIoU_8_strict", "fold 1")] == [pytest.approx((7 + 0.5) / 8 * 100), 0.0, 0.0]
    assert len((tmp_path / "o" / "scores.csv").read_text().splitlines()) == 33

    (runs / "rel_fold2_b5_g5_a270" / "metrics.json").unlink()
    with pytest.raises(FileNotFoundError):
        stf.main(["--runs", str(runs), "--arms", "rel", "--folds", "1", "2", "--output", str(tmp_path / "o")])

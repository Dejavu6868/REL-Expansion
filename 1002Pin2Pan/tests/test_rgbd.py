"""RGB+D baseline (raw depth as X): the config it trains with, its panorama input, and a CPU run from training
to the panorama evaluation."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_pano_transfer as ev  # noqa: E402
import train_rgbd as tr  # noqa: E402
from test_rgb_only import CONFIGS, hha_config, run, small_config  # noqa: E402


def test_config_changes_only_the_x_input_the_name_and_outputs(tmp_path):
    hha = hha_config()
    output = tmp_path / "run"
    config = tr.rgbd_config(hha, tmp_path / "RawDepth", output, tmp_path / "source")
    assert set(config) == set(hha)
    assert {key for key in hha if hha[key] != config[key]} == {
        "x_mode", "x_root_folder", "x_is_single_channel", "x_loader_adapter", "representation_protocol_id",
        "model_visible_x_channels", "comparison_arm", "arm_name", "experiment_name", "root_dir", "abs_dir",
        "output_dir", "log_dir", "tb_dir", "checkpoint_dir", "log_dir_link", "log_file", "link_log_file",
        "val_log_file", "link_val_log_file", "ddp_smoke_report",
    }
    assert config["x_mode"] == ev.RAW_DEPTH_X_MODE and config["x_root_folder"] == str(tmp_path / "RawDepth")
    assert config["seed"] == hha["seed"]
    with pytest.raises(ValueError, match="HHA"):
        tr.rgbd_config(json.loads((CONFIGS / "relplus.json").read_text()), tmp_path, output, tmp_path)


def test_panorama_input_is_the_high_byte_in_three_channels():
    raw = np.array([[0, 255, 256, 2047], [2048, 40000, 65535, 513]], dtype=np.uint16)
    x = ev.raw_depth_high8(raw)
    assert x.dtype == np.uint8 and x.shape == (2, 4, 3)
    assert (x[:, :, 0] == [[0, 0, 1, 7], [8, 156, 255, 2]]).all() and (x == x[:, :, :1]).all()


def write_launcher(path):
    path.write_text(
        "import sys\n"
        "sys.path.insert(0, {!r})\n"
        "sys.path.insert(0, {!r})\n".format(str(TOOLS), str(ev.DEFAULT_SOURCE_ROOT))
        + "import utils.training_protocol as protocol\n"
        "protocol.assert_training_ready = lambda config: {}\n"
        "protocol.assert_runtime_dataset_contract = lambda config, **_: {}\n"
        "import train_rgbd as tr\n"
        "tr.WORLD_SIZE = 1\n"
        "raise SystemExit(tr.main())\n",
        encoding="utf-8",
    )
    return path


def test_trains_and_evaluates_end_to_end(tmp_path):
    from test_cross_projection_synthetic import render_erp_raw_depth

    ev.import_frozen(ev.DEFAULT_SOURCE_ROOT)  # puts the frozen source on the path
    from models.encoders.dual_segformer import mit_b0

    rng = np.random.default_rng(0)
    cache, ids = tmp_path / "cache", ["s{}".format(i) for i in range(4)]
    for folder, make in (("RGB", lambda: rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)),
                         ("Label", lambda: rng.integers(0, 14, (64, 64), dtype=np.uint8)),
                         ("RawDepth", lambda: rng.integers(0, 256, (64, 64), dtype=np.uint8))):
        (cache / folder).mkdir(parents=True)
        for sample_id in ids:
            cv2.imwrite(str(cache / folder / (sample_id + ".png")), make())
    (cache / "train.txt").write_text("\n".join(ids) + "\n")
    torch.save(mit_b0().state_dict(), tmp_path / "mit_b0.pth")
    small_config(
        tmp_path / "hha.json", image_height=64, image_width=64, train_scale_array=[0.5, 1.0],
        num_workers=2, batch_size=2, num_train_imgs=4, num_eval_imgs=4, logical_samples_per_epoch=4, niters_per_epoch=2,
        rgb_root_folder=str(cache / "RGB"), gt_root_folder=str(cache / "Label"), x_root_folder=str(cache / "HHA"),
        train_source=str(cache / "train.txt"), eval_source=str(cache / "train.txt"),
        pretrained_model=str(tmp_path / "mit_b0.pth"),
    )
    run_dir = tmp_path / "rgbd"
    result = run([str(write_launcher(tmp_path / "launch.py")), "--config", str(tmp_path / "hha.json"),
                  "--depth-root", str(cache / "RawDepth"), "--smoke-iterations", "2", "--output", str(run_dir)])
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "X input: raw depth (uint8), replicated to 3 channels" in result.stdout
    resolved = json.loads((run_dir / "resolved_config.json").read_text())
    assert resolved["x_mode"] == ev.RAW_DEPTH_X_MODE and resolved["x_root_folder"] == str(cache / "RawDepth")
    assert json.loads((run_dir / "rgbd.json").read_text())["seed"] == 12345

    names = ["<UNK>_0"] + [name + "_1" for name in ev.EXPECTED_CLASSES[1:]]
    (tmp_path / "semantic_labels.json").write_text(json.dumps(names))
    folder = tmp_path / "s2d" / "area_5a" / "pano"
    for kind in ("rgb", "depth", "semantic"):
        (folder / kind).mkdir(parents=True)
    indices = rng.integers(0, len(names), size=(64, 128)).astype(np.uint32)
    cv2.imwrite(str(folder / "rgb" / "c_rgb.png"), rng.integers(0, 256, (64, 128, 3), dtype=np.uint8))
    cv2.imwrite(str(folder / "depth" / "c_depth.png"), render_erp_raw_depth(64, 128))
    cv2.imwrite(str(folder / "semantic" / "c_semantic.png"),
                np.dstack([indices % 256, indices // 256 % 256, indices // 65536]).astype(np.uint8))
    result = run([str(TOOLS / "eval_pano_transfer.py"), "--stanford-root", str(tmp_path / "s2d"),
                  "--semantic-labels", str(tmp_path / "semantic_labels.json"), "--areas", "area_5a",
                  "--config", str(run_dir / "resolved_config.json"), "--checkpoint",
                  str(run_dir / "checkpoints" / "epoch-1.pth"), "--expected-epoch", "1", "--height", "64",
                  "--width", "128", "--wrap-pad", "16", "--device", "cpu", "--eight-class-predictions",
                  "--save-predictions", str(tmp_path / "predictions"), "--output", str(tmp_path / "pano")])
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    metrics = json.loads((tmp_path / "pano" / "metrics.json").read_text())
    assert metrics["x_mode"] == ev.RAW_DEPTH_X_MODE and metrics["panorama_x_input"].startswith("high byte")
    saved = cv2.imread(str(tmp_path / "predictions" / "area_5a" / "c.png"), cv2.IMREAD_UNCHANGED)
    assert saved.shape == (64, 128) and set(np.unique(saved)) <= set(ev.eight_class_channels(resolved["class_names"]))

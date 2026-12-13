"""Checks for the gated SMMF evaluation (zone layout, row composition, gate counts).

The tests marked by the ``smmf`` fixture import the original Pano_MA_Seg code and are skipped
unless SMMF_ROOT points at it (SMMF_CKPT_KEYS at its smmf_ckpt_keys.json for the key check).
"""

import importlib
import json
import os
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import eval_smmf_gate as eg  # noqa: E402


def test_reference_plan_is_smmfs_layout():
    (smmf,) = eg.zone_plan(2048, 4096, [0, 484, 968], 652, 2 / 3)
    assert smmf["name"] == "smmf" and smmf["scale"] == 1
    assert smmf["crop"] == (1080, 1080) and smmf["pad"] == 652 and smmf["rows"] == [0, 484, 968]
    assert smmf["columns"] == [3444, 68, 788, 1508, 2228, 2948, 3668]
    assert eg.row_runs(smmf["keep"]) == [[0, 2048]]


def test_polar_plans_halve_the_outer_rows_and_keep_the_middle_row_native():
    polar, middle = eg.zone_plan(2048, 4096, [0, 484, 968], 652, 2 / 3, polar_scale=0.5)
    assert polar["input_size"] == [1024, 2048] and polar["crop"] == (540, 540) and polar["pad"] == 326
    assert polar["rows"] == [0, 484] and polar["columns"] == [1722, 34, 394, 754, 1114, 1474, 1834]
    assert eg.row_runs(polar["keep"]) == [[0, 484], [1564, 2048]]
    assert middle["scale"] == 1 and middle["crop"] == (1080, 1080) and middle["rows"] == [484]
    assert middle["columns"] == [3444, 68, 788, 1508, 2228, 2948, 3668]
    assert eg.row_runs(middle["keep"]) == [[484, 1564]]

    polar, middle = eg.zone_plan(2048, 4096, [0, 484, 968], 652, 2 / 3, polar_scale=0.5, middle_height=1366)
    assert polar["rows"] == [0, 484] and eg.row_runs(polar["keep"]) == [[0, 341], [1707, 2048]]
    assert middle["crop"] == (1366, 1080) and middle["rows"] == [341]
    assert eg.row_runs(middle["keep"]) == [[341, 1707]]


def test_whole_scale_and_five_row_plans():
    (whole,) = eg.zone_plan(2048, 4096, [0, 484, 968], 652, 2 / 3, whole_scale=0.5)
    assert whole["name"] == "whole" and whole["rows"] == [0, 242, 484] and whole["crop"] == (540, 540)
    assert whole["columns"] == [1722, 34, 394, 754, 1114, 1474, 1834]

    rows = [0, 242, 484, 726, 968]
    (smmf,) = eg.zone_plan(2048, 4096, rows, 652, 0.4)
    assert len(smmf["columns"]) == 11
    polar, middle = eg.zone_plan(2048, 4096, rows, 652, 0.4, polar_scale=0.5)
    assert polar["rows"] == [0, 121, 363, 484] and middle["rows"] == [484]
    assert polar["columns"] == [c // 2 for c in smmf["columns"]]


@pytest.mark.parametrize("kwargs", [
    dict(polar_scale=0.5, whole_scale=0.5),
    dict(polar_scale=1.0),
    dict(whole_scale=0.0),
    dict(middle_height=1366),
    dict(polar_scale=0.5, middle_height=1367),
    dict(polar_scale=0.5, middle_height=2048),
    dict(polar_scale=0.5, middle_height=1000),
    dict(polar_scale=0.3),
    dict(rows=[0, 400, 968], polar_scale=0.5),
    dict(rows=[0]),
    dict(rows=[0, 484, 1000]),
])
def test_bad_plans_are_rejected(kwargs):
    rows = kwargs.pop("rows", [0, 484, 968])
    with pytest.raises(ValueError):
        eg.zone_plan(2048, 4096, rows, 652, 2 / 3, **kwargs)


class FakeSegmentor:
    """Each call returns its zone's index everywhere; one gate choice per window, cycling 0..4."""

    def __init__(self, config, plan, gate_log):
        self.config, self.plan, self.gate_log, self.calls = config, plan, gate_log, []

    def scale_process_rgbX_smmf(self, image, modal_x, lat, ori_shape, crop, stride_rate, device):
        index = len(self.calls)
        spec = self.plan[index]
        assert image.shape[:2] == modal_x.shape[:2] == lat.shape == tuple(spec["input_size"])
        assert (self.config.smmf_pad_h, self.config.window_positions, crop) == (spec["pad"], spec["rows"], spec["crop"])
        self.calls.append(index)
        self.gate_log.extend(k % 5 for k in range(len(spec["rows"]) * len(spec["columns"])))
        return np.full(tuple(ori_shape) + (3,), float(index + 1), dtype=np.float32)


@pytest.mark.parametrize("middle_height", [None, 40])
def test_fused_scores_take_each_row_from_its_zone(middle_height):
    plan = eg.zone_plan(64, 128, [0, 16, 32], 20, 2 / 3, polar_scale=0.5, middle_height=middle_height,
                        crop=(32, 32))
    config = types.SimpleNamespace()
    gate_log = []
    counts = [np.zeros((len(z["rows"]), 5), dtype=np.int64) for z in plan]
    segmentor = FakeSegmentor(config, plan, gate_log)
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    lat = np.cos(np.linspace(-1.5, 1.5, 64))[:, None].repeat(128, 1)
    fused = eg.fused_scores(segmentor, config, plan, image, image.copy(), lat, "cpu", gate_log, counts)
    start = 16 if middle_height is None else 12
    expected = np.ones(64)
    expected[start:64 - start] = 2
    assert segmentor.calls == [0, 1]
    assert (fused == expected[:, None, None]).all()
    for z, count in zip(plan, counts):
        columns = len(z["columns"])
        assert count.sum() == len(z["rows"]) * columns
        assert count[0].tolist() == np.bincount(np.arange(columns) % 5, minlength=5).tolist()


def test_fused_scores_stay_at_the_scaled_size():
    plan = eg.zone_plan(64, 128, [0, 16, 32], 20, 2 / 3, whole_scale=0.5, crop=(32, 32))
    config = types.SimpleNamespace()
    gate_log = []
    counts = [np.zeros((len(z["rows"]), 5), dtype=np.int64) for z in plan]
    segmentor = FakeSegmentor(config, plan, gate_log)
    image = np.zeros((64, 128, 3), dtype=np.uint8)
    lat = np.zeros((64, 128))
    fused = eg.fused_scores(segmentor, config, plan, image, image.copy(), lat, "cpu", gate_log, counts, (32, 64))
    assert fused.shape == (32, 64, 3) and (fused == 1).all()
    assert counts[0].sum() == len(plan[0]["rows"]) * len(plan[0]["columns"])

    two_zones = eg.zone_plan(64, 128, [0, 16, 32], 20, 2 / 3, polar_scale=0.5, crop=(32, 32))
    with pytest.raises(ValueError):
        eg.fused_scores(segmentor, config, two_zones, image, image.copy(), lat, "cpu", gate_log, counts, (32, 64))


def stub_module(name, **attributes):
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


class EasyDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self[name] = value


def jit(*args, **kwargs):
    return args[0] if len(args) == 1 and callable(args[0]) and not kwargs else (lambda function: function)


@pytest.fixture
def smmf(monkeypatch):
    root = os.environ.get("SMMF_ROOT")
    if not root:
        pytest.skip("set SMMF_ROOT to the original Pano_MA_Seg folder")
    stubs = {
        "easydict": stub_module("easydict", EasyDict=EasyDict),
        "thop": stub_module("thop", profile=None, clever_format=None),
        "numba": stub_module("numba", jit=jit),
    }
    for name, module in stubs.items():  # only what this container lacks; the server has them
        try:
            importlib.import_module(name)
        except ImportError:
            monkeypatch.setitem(sys.modules, name, module)
    root = str(Path(root).resolve())
    path = list(sys.path)
    yield eg.import_smmf(root)
    for name, module in list(sys.modules.items()):
        if (getattr(module, "__file__", None) or "").startswith(root):
            del sys.modules[name]
    sys.path[:] = path


def normalized(image):
    return (image.astype(np.float64) / 255.0 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]


@pytest.mark.parametrize("middle_height", [None, 40])
def test_original_smmf_fusion_composes_the_zones(smmf, monkeypatch, middle_height):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    weights = np.random.default_rng(1).normal(size=(6, 13))

    def logits(rgb, modal_x):  # pixelwise, (h, w, 13)
        return np.concatenate([rgb, modal_x], axis=2) @ weights

    gate_log = []

    def network(segmentor, input_data, input_modal_x, lat, device):
        gate_log.append(len(gate_log) % 5)
        chw = logits(input_data.transpose(1, 2, 0), input_modal_x.transpose(1, 2, 0))
        return torch.from_numpy(np.exp(chw).transpose(2, 0, 1).astype(np.float32))

    config = smmf["config"]
    eg.configure(config, 2 / 3)
    segmentor = smmf["Evaluator"].__new__(smmf["Evaluator"])
    segmentor.class_num = 13
    segmentor.norm_mean = segmentor.norm_mean_x = config.norm_mean
    segmentor.norm_std = segmentor.norm_std_x = config.norm_std
    monkeypatch.setattr(smmf["Evaluator"], "val_func_process_rgbX", network)

    plan = eg.zone_plan(64, 128, [0, 16, 32], 20, 2 / 3, polar_scale=0.5, middle_height=middle_height,
                        crop=(32, 32))
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    modal_x = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    lat = np.cos(np.linspace(-1.5, 1.5, 64))[:, None].repeat(128, 1)
    counts = [np.zeros((len(z["rows"]), 5), dtype=np.int64) for z in plan]
    fused = eg.fused_scores(segmentor, config, plan, image, modal_x, lat, "cpu", gate_log, counts)

    expected = np.zeros_like(fused)
    for z in plan:  # windows counted from the plan's own geometry, then the pixelwise scores
        scale = z["scale"]
        rgb, x = (cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR) if scale != 1 else a
                  for a in (image, modal_x))
        count = np.zeros(rgb.shape[:2])
        for row in z["rows"]:
            for column in z["columns"]:
                count[row:row + z["crop"][0], (column + np.arange(z["crop"][1])) % rgb.shape[1]] += 1
        score = (count[:, :, None] * np.exp(logits(normalized(rgb), normalized(x)))).astype(np.float32)
        score = cv2.resize(score, (128, 64), interpolation=cv2.INTER_LINEAR)
        expected[z["keep"]] = score[z["keep"]]
    np.testing.assert_allclose(fused, expected, rtol=1e-5)
    assert [c.sum() for c in counts] == [len(z["rows"]) * len(z["columns"]) for z in plan]


def test_original_smmf_fusion_at_the_scaled_size(smmf, monkeypatch):
    """--score-at-scale: the original fusion's own scores, before its resize back to the panorama."""
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    weights = np.random.default_rng(1).normal(size=(6, 13))

    def logits(rgb, modal_x):  # pixelwise, (h, w, 13)
        return np.concatenate([rgb, modal_x], axis=2) @ weights

    gate_log = []

    def network(segmentor, input_data, input_modal_x, lat, device):
        gate_log.append(0)
        chw = logits(input_data.transpose(1, 2, 0), input_modal_x.transpose(1, 2, 0))
        return torch.from_numpy(np.exp(chw).transpose(2, 0, 1).astype(np.float32))

    config = smmf["config"]
    eg.configure(config, 2 / 3)
    segmentor = smmf["Evaluator"].__new__(smmf["Evaluator"])
    segmentor.class_num = 13
    segmentor.norm_mean = segmentor.norm_mean_x = config.norm_mean
    segmentor.norm_std = segmentor.norm_std_x = config.norm_std
    monkeypatch.setattr(smmf["Evaluator"], "val_func_process_rgbX", network)

    (z,) = plan = eg.zone_plan(64, 128, [0, 16, 32], 20, 2 / 3, whole_scale=0.5, crop=(32, 32))
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    modal_x = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    lat = np.cos(np.linspace(-1.5, 1.5, 64))[:, None].repeat(128, 1)
    counts = [np.zeros((len(z["rows"]), 5), dtype=np.int64)]
    small = eg.fused_scores(segmentor, config, plan, image, modal_x, lat, "cpu", gate_log, counts, (32, 64))
    native = eg.fused_scores(segmentor, config, plan, image, modal_x, lat, "cpu", gate_log, counts)

    rgb, x = (cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_LINEAR) for a in (image, modal_x))
    count = np.zeros((32, 64))
    for row in z["rows"]:
        for column in z["columns"]:
            count[row:row + 16, (column + np.arange(16)) % 64] += 1
    expected = (count[:, :, None] * np.exp(logits(normalized(rgb), normalized(x)))).astype(np.float32)
    np.testing.assert_allclose(small, expected, rtol=1e-5)
    # the default path is the same map resized back to the panorama
    np.testing.assert_allclose(native, cv2.resize(small, (128, 64), interpolation=cv2.INTER_LINEAR), rtol=1e-5)
    assert counts[0].sum() == 2 * len(z["rows"]) * len(z["columns"])


def test_input_pool_in_front_of_the_original_fusion_is_whole_scale_half(smmf, monkeypatch):
    torch = pytest.importorskip("torch")
    import eval_pano_transfer as ept

    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    weights = torch.from_numpy(np.random.default_rng(1).normal(size=(6, 13)).astype(np.float32))

    class PixelwiseNet(torch.nn.Module):
        def forward(self, rgb, modal_x, lat):
            return torch.einsum("bchw,ck->bkhw", torch.cat([rgb, modal_x], 1), weights)

    gate_log = []

    def network(segmentor, input_data, input_modal_x, lat, device):  # the original's tensor handling, on CPU
        gate_log.append(0)
        rgb, modal_x = (torch.from_numpy(np.ascontiguousarray(a[None], dtype=np.float32))
                        for a in (input_data, input_modal_x))
        return torch.exp(segmentor.val_func(rgb, modal_x, lat)[0])

    config = smmf["config"]
    eg.configure(config, 2 / 3)
    segmentor = smmf["Evaluator"].__new__(smmf["Evaluator"])
    segmentor.class_num = 13
    segmentor.norm_mean = segmentor.norm_mean_x = config.norm_mean
    segmentor.norm_std = segmentor.norm_std_x = config.norm_std
    monkeypatch.setattr(smmf["Evaluator"], "val_func_process_rgbX", network)

    rows, columns = np.meshgrid(np.linspace(0, 1, 512), np.linspace(0, 1, 256))
    image = (255 * np.stack([rows, columns, rows * columns], -1)).round().astype(np.uint8)  # smooth
    modal_x = image[:, :, ::-1].copy()
    lat = np.cos(np.linspace(-1.5, 1.5, 256))[:, None].repeat(512, 1)
    fused = {}
    for name, kwargs, val_func in (("pooled", {}, ept.input_pool_network(PixelwiseNet(), "avg", "avg")),
                                   ("half", {"whole_scale": 0.5}, PixelwiseNet())):
        plan = eg.zone_plan(256, 512, [0, 64, 128], 80, 2 / 3, crop=(128, 128), **kwargs)  # even geometry
        segmentor.val_func = val_func
        counts = [np.zeros((len(z["rows"]), 5), dtype=np.int64) for z in plan]
        fused[name] = eg.fused_scores(segmentor, config, plan, image, modal_x, lat, "cpu", gate_log, counts)
    # The original sums exp(logits) over windows and resizes the sum, so where the window count changes the
    # half-size pass blurs it over one native pixel; the pooled pass keeps it sharp. Elsewhere they agree.
    relative = np.abs(fused["pooled"] - fused["half"]) / fused["half"]
    assert np.median(relative) < 0.02
    assert (fused["pooled"].argmax(2) == fused["half"].argmax(2)).mean() > 0.99


@pytest.mark.parametrize("extra", [
    ["--input-pool", "avg", "avg", "--whole-scale", "0.5"],
    ["--input-pool", "avg", "avg", "--polar-scale", "0.5"],
    ["--input-pool", "bilinear", "avg"],
    ["--input-pool", "avg", "avg", "--pad", "651"],
])
def test_bad_input_pools_are_rejected_before_loading(monkeypatch, tmp_path, extra):
    monkeypatch.setattr(sys, "argv", [
        "eval_smmf_gate.py", "--smmf-root", str(tmp_path), "--data-root", str(tmp_path),
        "--checkpoint", str(tmp_path / "missing.pth"), "--output", str(tmp_path / "output"),
    ] + extra)
    with pytest.raises(SystemExit) as error:
        eg.main()
    assert error.value.code == 2
    assert not (tmp_path / "output").exists()


def test_original_model_matches_the_checkpoint_keys(smmf, tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    keys_path = os.environ.get("SMMF_CKPT_KEYS")
    if not keys_path:
        pytest.skip("set SMMF_CKPT_KEYS to smmf_ckpt_keys.json")
    network = eg.build_network(smmf, 2 / 3)
    expected = json.loads(Path(keys_path).read_text())
    assert {name: list(t.shape) for name, t in network.state_dict().items()} == expected

    gate_log = []
    network.backbone.Gate.register_forward_hook(
        lambda module, inputs, weight: gate_log.append(int(weight.argmax(1)[0]))
    )
    monkeypatch.chdir(tmp_path)  # the original forward appends gate logs to the working directory
    with torch.no_grad():
        out = network(torch.zeros(1, 3, 96, 64), torch.zeros(1, 3, 96, 64), 0)
    assert out.shape == (1, 13, 96, 64) and len(gate_log) == 1
    assert (tmp_path / "gate_selection.txt").read_text() == "Grid0:tensor([{}])\n".format(gate_log[0])


def test_sliding_plan_is_the_original_window_grid():
    (z,) = eg.sliding_plan(2048, 4096, 2 / 3)
    assert z["rows"] == [0, 720, 968]
    assert z["columns"] == [0, 720, 1440, 2160, 2880, 3016]  # nothing wraps across the seam
    assert z["keep"].all()


def test_smmfv2_plan_is_the_petal_layout_of_the_pinhole_runs():
    (z,) = eg.smmfv2_plan(2048, 4096)
    gores = z["gores"]
    assert (gores["rows"], gores["columns"]) == (890, 590) and z["crop"] == (445, 295)
    assert z["rows"] == [248, 910] and len(z["columns"]) == 7 and len(gores["labels"]) == 14
    assert eg.row_runs(z["keep"]) == [[248, 1800]]


def bare_segmentor(smmf):
    config = smmf["config"]
    eg.configure(config, 2 / 3)
    segmentor = smmf["Evaluator"].__new__(smmf["Evaluator"])
    segmentor.class_num = 13
    segmentor.norm_mean = segmentor.norm_mean_x = config.norm_mean
    segmentor.norm_std = segmentor.norm_std_x = config.norm_std
    return config, segmentor


def test_original_sliding_pass_sums_its_windows_without_wrapping(smmf, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)
    weights = np.random.default_rng(1).normal(size=(6, 13))

    def logits(rgb, modal_x):  # pixelwise, (h, w, 13)
        return np.concatenate([rgb, modal_x], axis=2) @ weights

    gate_log = []

    def network(segmentor, input_data, input_modal_x, lat, device):
        gate_log.append(len(gate_log) % 5)
        chw = logits(input_data.transpose(1, 2, 0), input_modal_x.transpose(1, 2, 0))
        return torch.from_numpy(np.exp(chw).transpose(2, 0, 1).astype(np.float32))

    config, segmentor = bare_segmentor(smmf)
    monkeypatch.setattr(smmf["Evaluator"], "val_func_process_rgbX", network)
    (z,) = plan = eg.sliding_plan(64, 128, 2 / 3, crop=(32, 32))
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    modal_x = rng.integers(0, 256, (64, 128, 3), dtype=np.uint8)
    lat = np.cos(np.linspace(-1.5, 1.5, 64))[:, None].repeat(128, 1)
    counts = [np.zeros((len(z["rows"]), 5), dtype=np.int64)]
    fused = eg.fused_scores(segmentor, config, plan, image, modal_x, lat, "cpu", gate_log, counts)

    count = np.zeros((64, 128))
    for row in z["rows"]:
        for column in z["columns"]:
            count[row:row + 32, column:column + 32] += 1
    assert count.min() >= 1 and z["columns"][-1] + 32 == 128
    expected = count[:, :, None] * np.exp(logits(normalized(image), normalized(modal_x)))
    np.testing.assert_allclose(fused, expected, rtol=1e-5)
    assert counts[0].sum() == len(z["rows"]) * len(z["columns"])


def test_smmfv2_reads_every_petal_back_and_gates_each_one(smmf):
    torch = pytest.importorskip("torch")
    import eval_pano_transfer as ept

    weights = torch.from_numpy(np.random.default_rng(1).normal(size=(6, 13)).astype(np.float32))
    gate_log, sizes = [], []

    class PixelwiseNet(torch.nn.Module):
        def forward(self, rgb, modal_x, index):
            gate_log.append(index % 5)
            sizes.append(tuple(rgb.shape))
            return torch.einsum("bchw,ck->bkhw", torch.cat([rgb, modal_x], 1), weights)

    config, segmentor = bare_segmentor(smmf)
    segmentor.val_func = ept.input_pool_network(PixelwiseNet(), *eg.SMMFV2["pool"])
    (z,) = plan = eg.smmfv2_plan(2048, 4096)
    rows, columns = np.meshgrid(np.linspace(0, 1, 4096), np.linspace(0, 1, 2048))
    image = (255 * np.stack([rows, columns, rows * columns], -1)).round().astype(np.uint8)  # smooth
    image[:, :8] = image[:, -8:] = 128  # no jump at the seam
    modal_x = image[:, :, ::-1].copy()
    lat = np.cos(np.linspace(-1.5, 1.5, 2048))[:, None].repeat(4096, 1)
    counts = [np.zeros((2, 5), dtype=np.int64)]
    fused = eg.fused_scores(segmentor, config, plan, image, modal_x, lat, "cpu", gate_log, counts)

    assert sizes == [(1, 3, 445, 295)] * 14 and counts[0].sum(1).tolist() == [7, 7]
    assert not fused[~z["keep"]].any()
    direct = (np.concatenate([normalized(image), normalized(modal_x)], 2) @ weights.numpy().astype(np.float64))
    inside = z["keep"]
    assert (fused[inside].argmax(2) == direct[inside].argmax(2)).mean() > 0.99

#!/usr/bin/env python3
"""Evaluate the trained gated SMMF checkpoint with SMMF's window layout, or with its polar rows at lower resolution.

Everything that touches the model runs inside the original Pano_MA_Seg code (``--smmf-root``):
its dataset reader, model builder, strict checkpoint loader, gate, and SMMF window fusion
(``Evaluator.scale_process_rgbX_smmf``: cyclic padding, exp(logits) summed over windows, the
two padded ends added). This script sets the evaluation fields of its config, calls that fusion
once per zone, and scores the result.

* Default: SMMF's own pass. Every window row runs on the native panorama.
* ``--polar-scale S``: every row except the centred middle one runs on the panorama resized by
  S (RGB, X and latitude with INTER_LINEAR, as the original multi-scale path), with window size,
  cyclic padding and row starts scaled by S; the fused map is resized back. Those rows give the
  prediction only outside the middle row. The middle row runs native and is the only source
  inside it. ``--middle-height H`` makes the middle windows H rows tall, centred.
* ``--whole-scale S``: every row on the panorama resized by S (the control).
* ``--score-at-scale`` (with ``--whole-scale``): the fused scores stay at the resized size and are
  compared with labels resized to it (INTER_NEAREST), instead of being resized back to 2048x4096.
  Same windows and fusion, less work per panorama; the fast test for screening checkpoints.
* ``--input-pool RGB X``: SMMF's own pass, with a fixed 2x2 pooling of RGB and X (avg, max or
  nearest) in front of the network and a 2x bilinear upsampling of its logits behind it
  (``eval_pano_transfer.input_pool_network``). Avg on both is ``--whole-scale 0.5`` as one
  model-level change.
* ``--inference sliding``: no SMMF. The original sliding-window pass (``Evaluator.scale_process_rgbX``):
  1080x1080 windows every 720 pixels from the top-left corner, the last row and column moved back to
  the panorama edge, nothing wrapped across the seam (3 x 6 windows).
* ``--inference smmfv2``: SMMFv2 as evaluated on the pinhole-trained models (``eval_pano_transfer.py
  --erp-gores 7 --erp-gore-hemispheres 10 --input-pool avg avg --erp-tile-black-cut 248 1800``): 14
  equal-area petals of 890x590, pooled 2x2 to 445x295, one petal per forward so the gate decides per
  petal, exp(logits) averaged over the petals covering a pixel. Rows outside 248..1800 get no prediction,
  so only the scores without black RGB pixels are reported.

Every run also scores without the labelled pixels whose RGB is black (``*_nonblack``), as Trans4PASS does.

``--x-root`` reads X from another folder of the same layout, e.g. the REL+ v3.1new cache of
``build_supervised_pano_cache.py`` (its v3_1new marker is required); pass the new checkpoint's
sha256 with ``--expected-sha256``.

``--fold F`` scores the test split of fold F (``fold<F>_test.txt``). ``--rotation PITCH ROLL YAW`` is one of
the 16 situations of the rotation test (``sga_rotation``): RGB is rotated with INTER_LINEAR and the label
with INTER_NEAREST after loading, and ``--x-root`` must be a cache that ``build_supervised_pano_cache.py``
built with the same ``--rotation`` (its marker is checked). The latitude input is not rotated: the network
is not told about the tilt.

The gate is unchanged: each window picks its own branch. A forward hook on ``backbone.Gate``
counts the choices per zone and row. Scores are SMMF's own 13-class metric (its
``compute_score``), plus per-band confusions for the 13-class argmax and for the argmax over
the 8 SPan8 classes. The original forward appends gate_selection.txt and gate_weights.txt to
the working directory, so inference runs from ``--output``.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import relplus_variant as rv
import sga_rotation as sga
from eval_pano_transfer import (EIGHT_CLASS_NAMES, INPUT_POOL_MODES, elevation_band_confusions, gore_grids,
                                input_pool_network, predict_gores, sliding_windows)

CLASS_NAMES = ["beam", "board", "bookcase", "ceiling", "chair", "clutter", "column", "door",
               "floor", "sofa", "table", "wall", "window"]
CROP = (1080, 1080)
GATE_BRANCHES = 5
SMMFV2 = {"gores": 7, "margin_deg": 10, "black_cut": (248, 1800), "pool": ("avg", "avg")}  # G2C
# model-100.pth of log_rebut/log_Stanford2D3DPano_rle_gate_mit_b2 (internal epoch 175).
EXPECTED_SHA256 = "a2b13d1a5a0036fe4371092af56c6989ab0efedf10d3b923dbcbfd62a7326ff6"
REPORTED_MIOU_PERCENT = 67.367  # val_2026_01_28_00_57_48.log
# Fields of the original config that the reader, builder and evaluator read; set explicitly
# because the current config.py selects Matterport.
EVAL_CONFIG = {
    "dataset_name": "Stanford2D3DPano",
    "num_classes": 13,
    "class_names": CLASS_NAMES,
    "x_name": "rle",
    "x_is_single_channel": False,
    "x_selected_channel": [],
    "in_chans": 3,
    "in_chans_x": 3,
    "backbone": "gate_mit_b2",
    "decoder": "MLPDecoder",
    "decoder_embed_dim": 512,
    "using_gate": True,
    "gate_cfg": {"soft_gate": False, "temp": 1.0},
    "eval_gate_cfg": {"soft_gate": False, "temp": 1.0},
    "using_smmf": True,
    "eval_crop_size": list(CROP),
    "eval_scale_array": [1],
    "eval_flip": False,
    "eval_reprojection": False,
    "use_guided_rotation": False,
}
SOURCE_FILES = (
    "config.py", "engine/evaluator.py", "models/builder.py", "models/encoders/dual_gate_segformer.py",
    "models/net_utils.py", "models/decoders/MLPDecoder.py", "dataloader/RGBXDataset.py",
    "dataloader/dataloader.py", "utils/transforms.py", "utils/metric.py", "utils/pyt_utils.py",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def scaled(value, scale):
    out = value * scale
    if abs(out - round(out)) > 1e-9:
        raise ValueError("{} x {} is not a whole pixel".format(value, scale))
    return int(round(out))


def window_columns(width, crop_width, pad, stride_rate):
    """Left columns of one row's windows in panorama coordinates, as scale_process_rgbX_smmf places them."""
    stride = int(np.ceil(crop_width * stride_rate))
    padded = width + 2 * pad
    count = int(np.ceil((padded - crop_width) / stride)) + 1
    return [(min(k * stride + crop_width, padded) - crop_width - pad) % width for k in range(count)]


def zone(name, scale, height, width, crop, pad, rows, keep, stride_rate):
    size = (scaled(height, scale), scaled(width, scale))
    crop = tuple(scaled(length, scale) for length in crop)
    rows = [scaled(row, scale) for row in rows]
    if size[0] <= crop[0] or size[1] <= crop[1]:  # the original then runs one whole-image pass
        raise ValueError("{} zone: windows {} do not tile a {} panorama".format(name, crop, size))
    if any(row < 0 or row + crop[0] > size[0] for row in rows):
        raise ValueError("{} zone: a window row leaves the panorama".format(name))
    return {
        "name": name,
        "scale": scale,
        "input_size": list(size),
        "crop": crop,
        "pad": scaled(pad, scale),
        "rows": rows,
        "columns": window_columns(size[1], crop[1], scaled(pad, scale), stride_rate),
        "stride_rate": stride_rate,
        "keep": keep,
    }


def zone_plan(height, width, rows, pad, stride_rate, polar_scale=None, middle_height=None,
              whole_scale=None, crop=CROP):
    """The zones of one pipeline; each zone's ``keep`` marks the panorama rows it predicts."""
    if polar_scale and whole_scale:
        raise ValueError("--polar-scale and --whole-scale are exclusive")
    if middle_height is not None and not polar_scale:
        raise ValueError("--middle-height needs --polar-scale")
    for scale in (polar_scale, whole_scale):
        if scale is not None and not 0 < scale < 1:
            raise ValueError("scales must lie in (0, 1)")
    covered = np.zeros(height, dtype=np.int64)
    for row in rows:
        covered[row:row + crop[0]] += 1
    if not covered.all():
        raise ValueError("window rows {} leave panorama rows uncovered".format(rows))
    everything = np.ones(height, dtype=bool)
    if not polar_scale:
        name = "whole" if whole_scale else "smmf"
        return [zone(name, whole_scale or 1, height, width, crop, pad, rows, everything, stride_rate)]

    middle = [row for row in rows if 2 * row + crop[0] == height]
    if len(middle) != 1:
        raise ValueError("--polar-scale needs exactly one centred window row")
    middle_height = middle_height or crop[0]
    if not crop[0] <= middle_height < height or (height - middle_height) % 2:
        raise ValueError("--middle-height must be in [{}, {}) with an even remainder".format(crop[0], height))
    start = (height - middle_height) // 2
    inside = np.zeros(height, dtype=bool)
    inside[start:start + middle_height] = True
    polar_rows = [row for row in rows if row != middle[0]]
    covered[:] = 0
    for row in polar_rows:
        covered[row:row + crop[0]] += 1
    if not covered[~inside].all():
        raise ValueError("the polar rows do not cover the panorama outside the middle zone")
    return [
        zone("polar", polar_scale, height, width, crop, pad, polar_rows, ~inside, stride_rate),
        zone("middle", 1, height, width, (middle_height, crop[1]), pad, [start], inside, stride_rate),
    ]


def sliding_plan(height, width, stride_rate, crop=CROP):
    """One zone: the windows of the original sliding-window pass (no SMMF)."""
    windows = sliding_windows(height, width, crop[0], crop[1], int(np.ceil(crop[0] * stride_rate)))
    return [{
        "name": "sliding", "scale": 1, "input_size": [height, width], "crop": tuple(crop), "pad": 0,
        "rows": sorted({top for top, _ in windows}), "columns": sorted({left for _, left in windows}),
        "stride_rate": stride_rate, "keep": np.ones(height, dtype=bool),
    }]


def smmfv2_plan(height, width):
    """One zone: SMMFv2's petals. ``rows`` are the petal tops, ``columns`` the central-meridian columns."""
    top, bottom = SMMFV2["black_cut"]
    gores = gore_grids(height, width, SMMFV2["gores"], int(round(SMMFV2["margin_deg"] / 180 * height)),
                       black_cut=(top, bottom))
    keep = np.zeros(height, dtype=bool)
    keep[top:bottom] = True
    return [{
        "name": "smmfv2", "scale": 1, "input_size": [height, width],
        "crop": (gores["rows"] // 2, gores["columns"] // 2), "pad": 0, "rows": sorted(set(gores["starts"])),
        "columns": [int(round((centre / 360 + 0.5) * width)) % width for centre in gores["centres_deg"]],
        "stride_rate": None, "keep": keep, "gores": gores,
    }]


def gore_scores(segmentor, gores, image, modal_x, lat, device):
    """SMMFv2 on the original network: mean exp(logits) of the petals covering each pixel, zeros elsewhere."""
    import torch

    rgb, x, _, _ = segmentor.process_image_rgbX(image, modal_x, lat)  # the original normalisation
    full = [torch.from_numpy(np.ascontiguousarray(array[None], dtype=np.float32)) for array in (rgb, x)]
    network = segmentor.val_func.to(device).eval()

    def petals(rgb, x):  # one petal per forward: the gate picks a branch per input
        return torch.cat([network(rgb[i:i + 1], x[i:i + 1], i) for i in range(len(rgb))])

    return predict_gores(petals, full, gores, device, exp_sum=True)[0].permute(1, 2, 0).cpu().numpy()


def row_runs(mask):
    """[start, end) runs of True rows."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    return edges.reshape(-1, 2).tolist()


def zone_scores(segmentor, config, zone_spec, image, modal_x, lat, device, output_size=None):
    """One call of the original SMMF fusion; exp(logit) sums at the panorama size, or at ``output_size``."""
    height, width = output_size or image.shape[:2]
    if zone_spec["name"] == "smmfv2":
        return gore_scores(segmentor, zone_spec["gores"], image, modal_x, lat, device)
    if zone_spec["name"] == "sliding":
        return segmentor.scale_process_rgbX(
            image, modal_x, lat, (height, width), zone_spec["crop"], zone_spec["stride_rate"], device)
    scale = zone_spec["scale"]
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        x_mode = cv2.INTER_NEAREST if modal_x.ndim == 2 else cv2.INTER_LINEAR
        modal_x = cv2.resize(modal_x, None, fx=scale, fy=scale, interpolation=x_mode)
        lat = cv2.resize(lat, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    config.smmf_pad_h = zone_spec["pad"]
    config.window_positions = list(zone_spec["rows"])
    return segmentor.scale_process_rgbX_smmf(
        image, modal_x, lat, (height, width), zone_spec["crop"], zone_spec["stride_rate"], device
    )


def fused_scores(segmentor, config, plan, image, modal_x, lat, device, gate_log, gate_counts, output_size=None):
    """Each panorama row from its own zone; gate choices counted per zone and window row.

    With ``output_size`` the plan's single zone is returned at that size.
    """
    if output_size is not None and len(plan) != 1:
        raise ValueError("output_size needs a one-zone plan")
    fused = None
    for zone_spec, counts in zip(plan, gate_counts):
        gate_log.clear()
        scores = zone_scores(segmentor, config, zone_spec, image, modal_x, lat, device, output_size)
        columns = len(zone_spec["columns"])
        if len(gate_log) != len(zone_spec["rows"]) * columns:
            raise RuntimeError("{} zone ran {} windows, expected {}".format(
                zone_spec["name"], len(gate_log), len(zone_spec["rows"]) * columns))
        for index, choice in enumerate(gate_log):
            counts[index // columns, choice] += 1
        if output_size is not None:
            return scores
        if fused is None:
            fused = np.zeros_like(scores)
        keep = zone_spec["keep"]
        fused[keep] = scores[keep]
    return fused


def import_smmf(root):
    """The original modules, imported from their root (config.py reads the working directory)."""
    root = Path(root).resolve()
    sys.path.insert(0, str(root))
    cwd = os.getcwd()
    os.chdir(root)
    try:
        from config import config
        from dataloader.RGBXDataset import RGBXDataset
        from dataloader.dataloader import ValPre
        from engine.evaluator import Evaluator
        from models.builder import EncoderDecoder
        from utils.metric import compute_score, hist_info
        from utils.pyt_utils import load_model
    finally:
        os.chdir(cwd)
    return {
        "config": config, "RGBXDataset": RGBXDataset, "ValPre": ValPre, "Evaluator": Evaluator,
        "EncoderDecoder": EncoderDecoder, "compute_score": compute_score, "hist_info": hist_info,
        "load_model": load_model,
    }


def configure(config, stride_rate):
    for key, value in EVAL_CONFIG.items():
        setattr(config, key, value)
    config.eval_stride_rate = stride_rate
    if not (np.allclose(config.norm_mean, [0.485, 0.456, 0.406])
            and np.allclose(config.norm_std, [0.229, 0.224, 0.225])):
        raise ValueError("the original config's normalisation is not ImageNet's")


def build_network(smmf, stride_rate):
    import torch.nn as nn

    configure(smmf["config"], stride_rate)
    network = smmf["EncoderDecoder"](cfg=smmf["config"], criterion=None, norm_layer=nn.BatchNorm2d, mode="eval")
    network.eval()
    return network


def data_setting(root, x_root=None, fold=1):
    return {
        "rgb_root": str(root / "image"), "rgb_format": "_rgb.png",
        "gt_root": str(root / "label"), "gt_format": "_semantic.png", "transform_gt": True,
        "x_root": str(x_root or root / "rle"), "x_format": "_hha.png", "x_single_channel": False,
        "regions_root": "", "regions_format": "", "lw_root": "", "lw_format": "",
        "train_source": str(root / "fold{}_train.txt".format(fold)),
        "eval_source": str(root / "fold{}_test.txt".format(fold)),
        "class_names": CLASS_NAMES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smmf-root", required=True, type=Path, help="original Pano_MA_Seg folder")
    parser.add_argument("--data-root", required=True, type=Path, help="datasets/Stanford2D3DPano")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--x-root", type=Path, default=None,
                        help="X folder (default <data-root>/rle); a REL+ cache's X folder needs its v3_1new marker")
    parser.add_argument("--fold", type=int, default=1, choices=(1, 2, 3))
    parser.add_argument("--rotation", type=int, nargs=3, default=[0, 0, 0], metavar=("PITCH", "ROLL", "YAW"))
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stride-rate", type=float, default=2 / 3)
    parser.add_argument("--rows", type=int, nargs="+", default=[0, 484, 968], help="window row starts")
    parser.add_argument("--pad", type=int, default=652, help="cyclic padding on each side")
    parser.add_argument("--polar-scale", type=float, default=None)
    parser.add_argument("--middle-height", type=int, default=None)
    parser.add_argument("--whole-scale", type=float, default=None)
    parser.add_argument("--score-at-scale", action="store_true",
                        help="with --whole-scale: score at the resized size, labels resized INTER_NEAREST")
    parser.add_argument("--input-pool", nargs=2, default=None, metavar=("RGB", "X"),
                        help="2x2 pooling of RGB and X ({}) in front of the network, logits upsampled 2x "
                        "behind it; SMMF's own pass only".format(", ".join(INPUT_POOL_MODES)))
    parser.add_argument("--inference", choices=("smmf", "sliding", "smmfv2"), default="smmf",
                        help="smmf (default), sliding (the original pass without SMMF) or smmfv2 (equal-area petals)")
    parser.add_argument("--limit", type=int, default=None, help="smoke runs only")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    for name in ("smmf_root", "data_root", "checkpoint", "output"):  # inference runs from --output
        setattr(args, name, getattr(args, name).resolve())
    marker = None
    if args.x_root is not None:
        args.x_root = args.x_root.resolve()
        marker = rv.read_marker(args.x_root.parent)
        if marker is None or marker["variant"] not in ("v3_1new", "rel"):
            parser.error("--x-root {} has no v3_1new or rel marker in its parent".format(args.x_root))
    rotation = sga.check_situation(args.rotation)
    if tuple((marker or {}).get("rotation", (0, 0, 0))) != rotation:
        parser.error("--rotation {} needs an --x-root built with the same rotation".format(rotation))

    if args.score_at_scale and not args.whole_scale:
        parser.error("--score-at-scale needs --whole-scale")
    if args.inference != "smmf" and (args.polar_scale or args.whole_scale or args.input_pool):
        parser.error("--inference {} takes no --polar-scale, --whole-scale or --input-pool".format(args.inference))
    if args.inference == "sliding":
        plan = sliding_plan(2048, 4096, args.stride_rate)
    elif args.inference == "smmfv2":
        plan = smmfv2_plan(2048, 4096)
        args.input_pool = list(SMMFV2["pool"])
    else:
        plan = zone_plan(2048, 4096, args.rows, args.pad, args.stride_rate, args.polar_scale,
                         args.middle_height, args.whole_scale)
    score_size = tuple(plan[0]["input_size"]) if args.score_at_scale else None
    if args.input_pool is not None and args.inference == "smmf":
        if any(mode not in INPUT_POOL_MODES for mode in args.input_pool):
            parser.error("--input-pool modes are {} (bilinear by 0.5 is avg)".format(", ".join(INPUT_POOL_MODES)))
        if args.polar_scale or args.whole_scale:
            parser.error("--input-pool goes in front of SMMF's own pass; drop --polar-scale and --whole-scale")
        geometry = list(CROP) + list(args.rows) + [args.pad] + list(plan[0]["columns"])
        if any(value % 2 for value in geometry):
            parser.error("--input-pool needs even window sizes, rows, padding and columns")
    output = args.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("{} is not empty; refusing to overwrite".format(output))
    output.mkdir(parents=True, exist_ok=True)
    digest = file_sha256(args.checkpoint)
    if digest != args.expected_sha256:
        raise ValueError("checkpoint sha256 {} is not the expected {}".format(digest, args.expected_sha256))

    import torch

    smmf = import_smmf(args.smmf_root)
    config = smmf["config"]
    network = build_network(smmf, args.stride_rate)
    checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
    smmf["load_model"](network, checkpoint["model"])  # strict
    epoch = checkpoint.get("epoch")
    del checkpoint
    gate_log = []
    network.backbone.Gate.register_forward_hook(
        lambda module, inputs, weight: gate_log.append(int(weight.argmax(1)[0]))
    )

    dataset = smmf["RGBXDataset"](data_setting(args.data_root, args.x_root, args.fold), "val", smmf["ValPre"]())
    dataset._file_names = dataset._file_names[: args.limit]
    segmentor = smmf["Evaluator"](dataset, config.num_classes, config.norm_mean, config.norm_std, network,
                                  config.eval_scale_array, config.eval_flip, [args.device])
    segmentor.val_func = network if args.input_pool is None else input_pool_network(network, *args.input_pool)

    eight = np.asarray([CLASS_NAMES.index(name) for name in EIGHT_CLASS_NAMES])
    gate_counts = [np.zeros((len(z["rows"]), GATE_BRANCHES), dtype=np.int64) for z in plan]
    bands = {}
    predicted_rows = np.logical_or.reduce([z["keep"] for z in plan])
    unpredicted = 0  # scored pixels (labelled, not black) in rows the pipeline does not predict
    names = []
    mapping = sga.source_map(2048, 4096, rotation)
    started = time.time()
    os.chdir(output)
    with torch.no_grad():
        for index in range(len(dataset)):
            sample = dataset[index]
            label = sample["label"]
            if sample["data"].shape[:2] != (2048, 4096) or label.shape != (2048, 4096):
                raise ValueError("{} is not 2048x4096".format(sample["fn"]))
            image = sample["data"]
            if rotation != (0, 0, 0):
                image = sga.rotate(image, rotation, mapping, cv2.INTER_LINEAR)
                label = sga.rotate(label, rotation, mapping, cv2.INTER_NEAREST)
            scores = fused_scores(segmentor, config, plan, image, sample["modal_x"], sample["lat"],
                                  args.device, gate_log, gate_counts, score_size)
            labels = {"": label, "_nonblack": np.where((image == 0).all(2), 255, label).astype(label.dtype)}
            unpredicted += int((labels["_nonblack"][~predicted_rows] != 255).sum())
            for key, prediction in (("13", scores.argmax(2)), ("8pred", eight[scores[:, :, eight].argmax(2)])):
                for suffix, target in labels.items():
                    if score_size is not None:
                        target = cv2.resize(target, score_size[::-1], interpolation=cv2.INTER_NEAREST)
                    confusion = elevation_band_confusions(config.num_classes, prediction, target, smmf["hist_info"])
                    bands[key + suffix] = bands.get(key + suffix, 0) + confusion
            names.append(sample["fn"])
            if index % 10 == 0 or index + 1 == len(dataset):
                print("{}/{} {} {:.0f}s".format(index + 1, len(dataset), sample["fn"], time.time() - started),
                      flush=True)

    for key, value in bands.items():
        np.save(output / "elevation_band_confusion{}.npy".format(("_" + key).replace("_13", "")), value)

    def score(confusion):
        return smmf["compute_score"](confusion.astype(np.float64), int(np.trace(confusion)), int(confusion.sum()))

    iou, mean_iou, _, freq_iou, _, mean_pixel_acc, pixel_acc = score(bands["13"].sum(0))
    _, nonblack_iou, _, _, _, _, nonblack_acc = score(bands["13_nonblack"].sum(0))
    all_pixels = args.inference != "smmfv2"  # SMMFv2 predicts nothing in the cut rows
    report = {
        "status": "SMOKE" if args.limit is not None else "COMPLETED",
        "pipeline": "polar" if args.polar_scale else ("whole" if args.whole_scale else args.inference),
        "checkpoint": {"path": str(args.checkpoint), "sha256": digest, "epoch": epoch},
        "smmf_root": str(args.smmf_root),
        "source_sha256": {name: file_sha256(args.smmf_root / name) for name in SOURCE_FILES},
        "torch_version": torch.__version__,
        "config": dict({key: getattr(config, key) for key in EVAL_CONFIG}, eval_stride_rate=args.stride_rate),
        "data_root": str(args.data_root),
        "fold": args.fold,
        "rotation_pitch_roll_yaw_deg": list(rotation),
        "x_root": str(args.x_root or args.data_root / "rle"),
        "relplus_marker": marker,
        "panoramas": len(names),
        "first_panoramas": names[:3],
        "panorama_size": [2048, 4096],
        "score_size": list(score_size or (2048, 4096)),
        "zones": [
            {
                "name": z["name"], "scale": z["scale"], "input_size": z["input_size"], "window_size": list(z["crop"]),
                "cyclic_pad": z["pad"], "window_rows": z["rows"], "window_columns": z["columns"],
                "predicts_rows": row_runs(z["keep"]),
                "gate_counts_per_window_row": counts.tolist(),
            }
            for z, counts in zip(plan, gate_counts)
        ],
        "fusion": {
            "smmf": "original scale_process_rgbX_smmf: sum of exp(logits), cyclic ends added",
            "sliding": "original scale_process_rgbX: sum of exp(logits), no wrap across the seam",
            "smmfv2": "mean exp(logits) of the petals covering a pixel, read back bilinear; one petal per forward",
        }[args.inference],
        "smmfv2": None if args.inference != "smmfv2" else dict(
            SMMFV2, petal_size=[plan[0]["gores"]["rows"], plan[0]["gores"]["columns"]],
            network_input_size=list(plan[0]["crop"]), petals_per_pixel=plan[0]["gores"]["gores_per_pixel"],
            scored_pixels_without_prediction=unpredicted),
        "input_pool": None if args.input_pool is None else {
            "rgb": args.input_pool[0], "x": args.input_pool[1], "factor": 2,
            "logits": "upsampled 2x (bilinear) to the window size before exp and fusion",
        },
        "mIoU_13_percent": 100 * float(mean_iou) if all_pixels else None,
        "pixel_accuracy_percent": 100 * float(pixel_acc) if all_pixels else None,
        "freq_iou_percent": 100 * float(freq_iou) if all_pixels else None,
        "mean_pixel_accuracy_percent": 100 * float(mean_pixel_acc) if all_pixels else None,
        "per_class_iou_percent": dict(zip(CLASS_NAMES, (100 * iou).round(3).tolist())) if all_pixels else None,
        "mIoU_13_nonblack_percent": 100 * float(nonblack_iou),
        "pixel_accuracy_nonblack_percent": 100 * float(nonblack_acc),
        "reported_smmf_mIoU_13_percent": REPORTED_MIOU_PERCENT if digest == EXPECTED_SHA256 else None,
        "seconds": round(time.time() - started),
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("mIoU (13 classes) {}%, without black RGB pixels {:.3f}%".format(
        "{:.3f}".format(report["mIoU_13_percent"]) if all_pixels else "n/a", report["mIoU_13_nonblack_percent"]))


if __name__ == "__main__":
    main()

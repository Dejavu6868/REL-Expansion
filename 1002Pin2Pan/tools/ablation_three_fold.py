#!/usr/bin/env python3
"""Three-fold table of the inference ablation: every arm (REL, REL+) under every inference (sliding, SMMF, SMMFv2).

Reads ``<runs>/<arm>_<inference>_fold<F>/`` as ``eval_smmf_gate.py --fold F --inference <inference>`` writes it.
One arm and fold must use one checkpoint for all its inferences. For every arm and inference: the score of each
fold and the plain mean over the folds. Nothing is pooled across folds.

Metrics, all without the labelled pixels whose RGB is black (SMMFv2 predicts nothing there): the 13-class mIoU
and pixel accuracy of metrics.json, and the strict 8-class mIoU of the 8-class-argmax confusion (as
``sga_three_fold.py``). ``mIoU_13_all_pixels`` is added for the inferences that predict every row.

    python ablation_three_fold.py --runs <folder> --arms rel relplus --output <folder>
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from sga_three_fold import strict8_miou

INFERENCES = ("sliding", "smmf", "smmfv2")
METRICS = ("mIoU_13", "pixel_accuracy", "mIoU_8_strict", "mIoU_13_all_pixels")


def read_run(folder, fold, inference):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if report["status"] != "COMPLETED" or report["pipeline"] != inference or report["fold"] != fold:
        raise ValueError("{} is not a completed {} run of fold {}".format(folder, inference, fold))
    if any(report["rotation_pitch_roll_yaw_deg"]):
        raise ValueError("{} is a rotated run".format(folder))
    bands = np.load(folder / "elevation_band_confusion_8pred_nonblack.npy", allow_pickle=False)
    return {"mIoU_13": report["mIoU_13_nonblack_percent"],
            "pixel_accuracy": report["pixel_accuracy_nonblack_percent"],
            "mIoU_8_strict": strict8_miou(bands.sum(0)), "mIoU_13_all_pixels": report["mIoU_13_percent"],
            "checkpoint": report["checkpoint"]["sha256"]}


def summarise(runs, arms, inferences, folds):
    rows = []
    for arm in arms:
        results = {(inference, fold): read_run(runs / "{}_{}_fold{}".format(arm, inference, fold), fold, inference)
                   for inference in inferences for fold in folds}
        for fold in folds:
            if len({results[inference, fold]["checkpoint"] for inference in inferences}) != 1:
                raise ValueError("{} fold {}: the inferences do not share one checkpoint".format(arm, fold))
        for inference in inferences:
            for metric in METRICS:
                scores = [results[inference, fold][metric] for fold in folds]
                if None in scores:  # all-pixel score of an inference that leaves rows unpredicted
                    continue
                rows.append([arm, inference, metric] + [round(score, 3) for score in scores]
                            + [round(float(np.mean(scores)), 3)])
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--inferences", nargs="+", default=list(INFERENCES), choices=INFERENCES)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3], choices=(1, 2, 3))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    rows = summarise(args.runs, args.arms, args.inferences, args.folds)
    header = ["arm", "inference", "metric"] + ["fold {}".format(fold) for fold in args.folds] + ["mean"]
    args.output.mkdir(parents=True, exist_ok=True)
    with open(args.output / "ablation.csv", "w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerows([header] + rows)
    for row in rows:
        print("{:8s} {:8s} {:19s}".format(*row[:3]) + " ".join("{:7.3f}".format(value) for value in row[3:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

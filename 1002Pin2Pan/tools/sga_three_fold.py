#!/usr/bin/env python3
"""Three-fold summary of the 16-situation rotation test.

Reads ``<runs>/<arm>_fold<F>_<situation>/metrics.json`` and ``elevation_band_confusion_8pred.npy`` as
``eval_smmf_gate.py --fold F --rotation ...`` writes them (situation names: ``sga_rotation.situation_name``).
For every arm and metric: Mean, sample Variance (n - 1) and Range (max - min) of the 16 scores inside
each fold, then the plain mean of each statistic over the folds. Nothing is pooled across folds.

Metrics: the 13-class mIoU and pixel accuracy of metrics.json, and the strict 8-class mIoU of the
8-class-argmax confusion (ground truth of the 5 other classes ignored, as code/rescore8_bands.py).

    python sga_three_fold.py --runs <folder> --arms rel relplus --output <folder>
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import sga_rotation as sga

KEEP = [3, 4, 7, 8, 9, 10, 11, 12]  # ceiling chair door floor sofa table wall window
METRICS = ("mIoU_13", "pixel_accuracy", "mIoU_8_strict")


def strict8_miou(confusion):
    rows = confusion[KEEP].astype(np.float64)
    tp = rows[np.arange(8), KEEP]
    union = rows.sum(1) + rows[:, KEEP].sum(0) - tp
    return float(np.nanmean(np.divide(tp, union, out=np.full(8, np.nan), where=union > 0)) * 100)


def read_run(folder, fold, rotation):
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    if report["status"] != "COMPLETED" or report["pipeline"] != "smmf":
        raise ValueError("{} is not a completed SMMF run".format(folder))
    if report["fold"] != fold or tuple(report["rotation_pitch_roll_yaw_deg"]) != rotation:
        raise ValueError("{} holds fold {} rotation {}".format(
            folder, report["fold"], report["rotation_pitch_roll_yaw_deg"]))
    bands = np.load(folder / "elevation_band_confusion_8pred.npy", allow_pickle=False)
    return {"mIoU_13": report["mIoU_13_percent"], "pixel_accuracy": report["pixel_accuracy_percent"],
            "mIoU_8_strict": strict8_miou(bands.sum(0)), "checkpoint": report["checkpoint"]["sha256"],
            "panoramas": report["panoramas"]}


def fold_statistics(scores):
    """Mean, sample variance and range of one fold's 16 scores."""
    scores = np.asarray(scores, dtype=np.float64)
    return {"mean": scores.mean(), "variance": scores.var(ddof=1), "range": scores.max() - scores.min()}


def summarise(runs, arms, folds):
    """rows of scores.csv and rows of summary.csv."""
    score_rows, summary_rows = [], []
    for arm in arms:
        per_fold = {}
        for fold in folds:
            results = [read_run(runs / "{}_fold{}_{}".format(arm, fold, sga.situation_name(r)), fold, r)
                       for r in sga.SITUATIONS]
            if len({r["checkpoint"] for r in results}) != 1 or len({r["panoramas"] for r in results}) != 1:
                raise ValueError("{} fold {}: the 16 runs do not share one checkpoint and test set".format(arm, fold))
            for rotation, result in zip(sga.SITUATIONS, results):
                score_rows.append([arm, fold, *rotation] + [round(result[m], 3) for m in METRICS])
            per_fold[fold] = {m: fold_statistics([r[m] for r in results]) for m in METRICS}
        for metric in METRICS:
            for fold in folds:
                stats = per_fold[fold][metric]
                summary_rows.append([arm, metric, "fold {}".format(fold)]
                                    + [round(stats[k], 3) for k in ("mean", "variance", "range")])
            summary_rows.append([arm, metric, "mean of folds " + " ".join(map(str, folds))] + [
                round(float(np.mean([per_fold[f][metric][k] for f in folds])), 3)
                for k in ("mean", "variance", "range")])
    return score_rows, summary_rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", required=True, type=Path)
    parser.add_argument("--arms", nargs="+", required=True)
    parser.add_argument("--folds", type=int, nargs="+", default=[1, 2, 3], choices=(1, 2, 3))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    score_rows, summary_rows = summarise(args.runs, args.arms, args.folds)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, header, rows in (
        ("scores.csv", ["arm", "fold", "pitch", "roll", "yaw"] + list(METRICS), score_rows),
        ("summary.csv", ["arm", "metric", "folds", "mean", "variance", "range"], summary_rows),
    ):
        with open(args.output / name, "w", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerows([header] + rows)
    for row in summary_rows:
        print("{:8s} {:15s} {:22s} mean {:7.3f} variance {:6.3f} range {:6.3f}".format(*row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

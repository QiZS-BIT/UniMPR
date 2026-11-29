#!/usr/bin/env python3
"""Evaluate one dataset. The sequence is --split, or the default listed in the README."""

import argparse
import os
import random
import subprocess

import numpy as np
import torch

DATASETS = {
    "nusc": ("UNIMPR_NUSC_TEST_SPLIT", "bs", ["bs", "son", "sq"]),
    "mulran": ("UNIMPR_MULRAN_TEST_SPLIT", "sejong", ["sejong", "riverside", "dcc"]),
    "nclt": (
        "UNIMPR_NCLT_TEST_SPLIT",
        "2012-02-04",
        ["2012-02-04", "2012-06-15", "2012-09-28", "2013-02-23", "2013-04-05"],
    ),
    "oxford": (
        "UNIMPR_OXFORD_TEST_SPLIT",
        "2019-01-18-14-46-59",
        ["2019-01-18-14-46-59", "2019-01-16-14-15-33"],
    ),
    "boreas": (
        "UNIMPR_BOREAS_TEST_SPLIT",
        "2021-04-29-15-55",
        ["2021-04-29-15-55", "2021-09-14-20-00", "2021-11-16-14-10", "2021-01-26-11-22"],
    ),
    "kitti": ("UNIMPR_KITTI_TEST_SPLIT", "00", ["00", "02", "05"]),
}


def _loader(dataset):
    if dataset == "nusc":
        from dataset.NuScenes.nuscenes_dataloader import make_dataloader
    elif dataset == "mulran":
        from dataset.MulRan.mulran_dataloader import make_dataloader
    elif dataset == "nclt":
        from dataset.NCLT.nclt_dataloader import make_dataloader
    elif dataset == "oxford":
        from dataset.OxfordRadar.oxford_dataloader import make_dataloader
    elif dataset == "boreas":
        from dataset.Boreas.boreas_dataloader import make_dataloader
    else:
        raise ValueError(dataset)
    return make_dataloader


def _needs_radar(dataset):
    return dataset in ("nusc", "mulran", "oxford", "boreas")


def _has_png(directory):
    if not os.path.isdir(directory):
        return False
    return any(name.endswith(".png") for name in os.listdir(directory))


def _eval_files_ready(dataset):
    from config.params_full import ModelParamsFull

    params = ModelParamsFull()
    split_param = {
        "nusc": params.nusc_param,
        "mulran": params.mulran_param,
        "nclt": params.nclt_param,
        "oxford": params.oxford_param,
        "boreas": params.boreas_param,
        "kitti": params.kitti_param,
    }[dataset]
    split = split_param.splits["test"]
    needed = split.info + split.database + split.test_query
    if not all(os.path.isfile(path) for path in needed):
        return False
    if not _has_png(os.path.join(split.bev, "lidar")):
        return False
    if _needs_radar(dataset) and not _has_png(os.path.join(split.bev, "radar")):
        return False
    return True


def _prepare(dataset, split):
    if _eval_files_ready(dataset):
        print(f"Using existing files for {dataset} {split}")
        return
    root = os.path.dirname(os.path.abspath(__file__))
    script = os.path.join(root, "scripts", "prepare.sh")
    print(f"Preparing {dataset} {split}")
    subprocess.check_call(["bash", script, dataset, split], cwd=root)


def main():
    parser = argparse.ArgumentParser(description="Evaluate UniMPR on one public dataset.")
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument("--split", default=None, help="Test sequence. Omit it to use that dataset's default.")
    parser.add_argument("--skip-prep", action="store_true", help="Do not build missing info, index, or BEV files.")
    args = parser.parse_args()
    env_name, default_split, choices = DATASETS[args.dataset]
    if args.split is not None and args.split not in choices:
        joined = ", ".join(choices)
        raise SystemExit(f"Unknown split '{args.split}' for {args.dataset}. Choices: {joined}")
    split = args.split if args.split is not None else os.environ.get(env_name, default_split)
    if split not in choices:
        joined = ", ".join(choices)
        raise SystemExit(f"Unknown split '{split}' for {args.dataset}. Choices: {joined}")
    os.environ[env_name] = split
    if not args.skip_prep:
        _prepare(args.dataset, split)
    print(f"Evaluate {args.dataset} split {split}")

    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if args.dataset == "kitti":
        from evaluate import run_kitti
        run_kitti()
        return
    from evaluate import run
    run(_loader(args.dataset))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Recall and F1 evaluation for a dataset dataloader factory."""

import sys

import faiss
import numpy as np
import torch
from tqdm import tqdm

from config.params_full import ModelParamsFull
from modules.LCRFusionGCNExp import LCRFusionGCNExp
from utils.inputs import prepare_inputs


def _f1(recalls, precisions):
    recalls = np.asarray(recalls)
    precisions = np.asarray(precisions)
    order = np.argsort(recalls)
    recalls = recalls[order]
    precisions = precisions[order]
    scores = 2 * precisions * recalls / np.maximum(precisions + recalls, 1e-12)
    print("f1 score: ", float(scores.max()))
    return scores


def run_kitti():
    """KITTI has no separate database. Skip the first 100 frames and search earlier ones."""
    params = ModelParamsFull()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LCRFusionGCNExp.create().to(device)
    if params.resume_checkpoint and params.checkpoint_path:
        checkpoint = torch.load(params.checkpoint_path, map_location="cpu")
        state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        model.load_state_dict(state)
    else:
        print("Zero-shot test")
    from dataset.KITTI.kitti_dataloader import make_dataloader
    loader, dataset = make_dataloader("test", params)
    database = []
    top_n = [1, 5, 10, 20]
    hits = np.zeros(len(top_n))
    total = 0
    truths = []
    nearest = []
    distances_top = []
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader)):
            image, lidar, meta, lidar_bev, radar_bev = prepare_inputs(batch, device)
            _, _, _, descriptor = model(image, lidar, meta, lidar_bev, radar_bev)
            vector = descriptor[0].detach().cpu().numpy().astype(np.float32)
            if batch_idx <= 100:
                database.append(vector)
                continue
            positives = dataset.get_positives(batch_idx)
            if positives[0].shape[0] == 0:
                database.append(vector)
                continue
            database_np = np.asarray(database, dtype=np.float32)
            index = faiss.IndexFlatL2(params.output_dim)
            index.add(database_np[: batch_idx - 100])
            distances, predictions = index.search(vector[np.newaxis, :], 100)
            truths.append(np.asarray(positives[0]))
            nearest.append(predictions[0, 0])
            distances_top.append(distances[0, 0])
            total += 1
            for rank, n in enumerate(top_n):
                if np.any(np.in1d(predictions[0, :n], np.asarray(positives[0]))):
                    hits[rank:] += 1
                    break
            database.append(vector)
    recall = hits / float(total) * 100.0
    print(f"Recall@1: {float(recall[0]):.2f}")
    print(f"Recall@5: {float(recall[1]):.2f}")
    print(f"Recall@10: {float(recall[2]):.2f}")
    print(f"Recall@20: {float(recall[3]):.2f}")
    dists = np.asarray(distances_top)
    dists_min = float(dists.min())
    dists_max = float(dists.max())
    if dists_min - 0.1 > 0:
        dists_min -= 0.1
    recalls = []
    precisions = []
    for threshold in np.linspace(dists_min, dists_max + 0.1, 1000):
        true_positive = false_positive = false_negative = true_negative = 0
        for query_index, distance in enumerate(dists):
            accepted = distance < threshold
            matched = np.any(np.in1d(nearest[query_index], truths[query_index]))
            if accepted and matched:
                true_positive += 1
            elif accepted:
                false_positive += 1
            elif matched:
                false_negative += 1
            else:
                true_negative += 1
        if true_positive + false_negative == 0 or true_positive + false_positive == 0:
            continue
        recalls.append(true_positive / (true_positive + false_negative))
        precisions.append(true_positive / (true_positive + false_positive))
    if recalls:
        _f1(recalls, precisions)
    return recall


def run(make_dataloader):
    params = ModelParamsFull()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LCRFusionGCNExp.create().to(device)
    if params.resume_checkpoint and params.checkpoint_path:
        checkpoint = torch.load(params.checkpoint_path, map_location="cpu")
        state = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        model.load_state_dict(state)
    else:
        print("Zero-shot test")
    loader, dataset = make_dataloader("test", params)
    database = []
    queries = []
    model.eval()
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(loader)):
            image, lidar, meta, lidar_bev, radar_bev = prepare_inputs(batch, device)
            _, _, _, descriptor = model(image, lidar, meta, lidar_bev, radar_bev)
            for row in range(descriptor.shape[0]):
                vector = descriptor[row].detach().cpu().numpy()
                if batch_idx * params.test_batch_size + row < dataset.num_db:
                    database.append(vector)
                else:
                    queries.append(vector)
    queries = np.asarray(queries, dtype=np.float32)
    database = np.asarray(database, dtype=np.float32)
    index = faiss.IndexFlatL2(params.output_dim)
    index.add(database)
    distances, predictions = index.search(queries, min(50, len(database)))
    positives = dataset.get_positives()
    total = len(queries)
    no_gt = 0
    top_n = [1, 5, 10, 20, max(int(total * 0.01), 1)]
    hits = np.zeros(len(top_n))
    for query_index in range(total):
        truth = np.asarray(positives[query_index])
        if truth.size == 0:
            no_gt += 1
            continue
        for rank, n in enumerate(top_n):
            if np.any(np.in1d(predictions[query_index, :n], truth)):
                hits[rank:] += 1
                break
    scored = total - no_gt
    recall = hits / float(scored) * 100.0
    print(f"Recall@1: {float(recall[0]):.2f}")
    print(f"Recall@5: {float(recall[1]):.2f}")
    print(f"Recall@10: {float(recall[2]):.2f}")
    print(f"Recall@20: {float(recall[3]):.2f}")
    print(f"Recall@1percent: {float(recall[4]):.2f}")

    distances, predictions = index.search(queries, len(database))
    dists = distances[:, 0]
    dists_min = float(dists.min())
    dists_max = float(dists.max())
    if dists_min - 0.1 > 0:
        dists_min -= 0.1
    thresholds = np.linspace(dists_min, dists_max + 0.1, 1000)
    recalls = []
    precisions = []
    for threshold in thresholds:
        true_positive = false_positive = false_negative = true_negative = 0
        for query_index in range(dists.shape[0]):
            accepted = dists[query_index] < threshold
            matched = np.any(np.in1d(predictions[query_index, 0], positives[query_index]))
            if accepted and matched:
                true_positive += 1
            elif accepted:
                false_positive += 1
            elif matched:
                false_negative += 1
            else:
                true_negative += 1
        if true_positive + false_negative == 0 or true_positive + false_positive == 0:
            continue
        recalls.append(true_positive / (true_positive + false_negative))
        precisions.append(true_positive / (true_positive + false_positive))
    if recalls:
        _f1(recalls, precisions)
    return recall


if __name__ == "__main__":
    sys.maxsize = 3000

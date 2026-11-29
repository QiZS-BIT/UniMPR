#!/usr/bin/env python3
"""Four-stage UniMPR training.

Stages and epoch counts come from scripts/registry.py (LiDAR 4, radar 11,
camera 6, multimodal 8). UNIMPR_SMOKE_STEPS stops after that many optimizer
steps without changing those epoch counts.
"""

import os
import pickle
import random
import sys

import numpy as np
import torch
from tensorboardX import SummaryWriter
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

from config.params_full import ModelParamsFull
from config.paths import ensure_dir, output_root
from config.splits import activate
from dataset.MulRan.mulran_dataloader import make_dataloader as make_dataloader_mulran
from dataset.NCLT.nclt_dataloader import make_dataloader as make_dataloader_nclt
from dataset.NuScenes.nuscenes_dataloader import make_dataloader as make_dataloader_nusc
from dataset.OxfordRadar.oxford_dataloader import make_dataloader as make_dataloader_oxford
from modules.LCRFusionGCNExp import LCRFusionGCNExp
from modules.LCRFusionGCNExpC import LCRFusionGCNExpC
from modules.LCRFusionGCNExpL import LCRFusionGCNExpL
from modules.LCRFusionGCNExpR import LCRFusionGCNExpR
from modules.loss import triplet_loss
from scripts.registry import GATE_LOSS_WEIGHT, STAGES
from utils.inputs import prepare_inputs

LOADERS = {
    "nusc": make_dataloader_nusc,
    "mulran": make_dataloader_mulran,
    "nclt": make_dataloader_nclt,
    "oxford": make_dataloader_oxford,
}
PARAMS = {
    "nusc": "nusc_param",
    "mulran": "mulran_param",
    "nclt": "nclt_param",
    "oxford": "oxford_param",
}
SENSORS = {
    "nusc": {"l", "c", "r"},
    "mulran": {"l", "r"},
    "nclt": {"l", "c"},
    "oxford": {"l", "c", "r"},
}


def _split_name(dataset_name, stage):
    if dataset_name == "nusc":
        return "train"
    if stage == "mm":
        return "train_mm"
    return f"train_{stage}"


def _has_file(directory):
    if not os.path.isdir(directory):
        return False
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.is_file():
                return True
    return False


def _camera_file_exists(info_path, raw_root):
    with open(info_path, "rb") as handle:
        infos = pickle.load(handle)
    cameras = infos[0].get("cam_infos") or {}
    if not cameras:
        return False
    filename = next(iter(cameras.values()))["filename"]
    path = filename if os.path.isabs(filename) else os.path.join(raw_root, filename)
    return os.path.isfile(path)


def _neg_index_bytes(param):
    total = 0
    for db_path, query_path in zip(param.database_index_list, param.train_query_index_list):
        database = np.load(db_path, mmap_mode="r")
        query = np.load(query_path, mmap_mode="r")
        total += int(database.shape[0]) * int(query.shape[0]) * 8
    return total


def _readable(param, modalities):
    for path in param.info_root:
        if not os.path.isfile(path):
            return False, f"missing info {path}"
    if "l" in modalities and not _has_file(os.path.join(param.bev_dataset_root, "lidar")):
        return False, f"missing lidar BEV under {param.bev_dataset_root}"
    if "r" in modalities and not _has_file(os.path.join(param.bev_dataset_root, "radar")):
        return False, f"missing radar BEV under {param.bev_dataset_root}"
    if "c" in modalities and not _camera_file_exists(param.info_root[0], getattr(param, "raw_root", "")):
        return False, f"camera files from {param.info_root[0]} are not readable"
    return True, ""


def _build_model(stage, params):
    weights = ResNet18_Weights.DEFAULT
    if stage == "l":
        model = LCRFusionGCNExpL.create(weights=weights)
    elif stage == "r":
        model = LCRFusionGCNExpR.create(weights=weights)
    elif stage == "c":
        model = LCRFusionGCNExpC.create(weights=weights)
    else:
        model = LCRFusionGCNExp.create(weights=weights)
        model.modality_dropout = params.modality_dropout
    return model


def _load_state(path):
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint
    return {"state_dict": checkpoint}


def _forward(model, stage, batch, device):
    image, lidar, meta, lidar_bev, radar_bev = prepare_inputs(batch, device)
    if stage == "l":
        outputs = model(lidar_bev, lidar_bev, lidar_bev, lidar_bev, lidar_bev)
    elif stage == "r":
        outputs = model(radar_bev, radar_bev, radar_bev, radar_bev, radar_bev)
    elif stage == "c":
        outputs = model(image, lidar, meta, meta, meta)
    else:
        outputs = model(image, lidar, meta, lidar_bev, radar_bev)
    return outputs[3]


def _triplet(descriptors, batch_size, pos_num, neg_num, margin):
    descriptors = descriptors.view(batch_size, 12, -1)
    loss = descriptors.new_zeros(())
    for descriptor in descriptors:
        anchor, positive, negative = torch.split(descriptor, [1, pos_num, neg_num], dim=0)
        loss = loss + triplet_loss(anchor, positive, negative, margin, lazy=True)
    return loss / batch_size


class Trainer:
    def __init__(self, params, stage, smoke_steps):
        self.params = params
        self.stage = stage
        self.spec = STAGES[stage]
        self.smoke_steps = smoke_steps
        self.weights_root = ensure_dir(os.path.join(params.training_root, "weights"))
        self.logs_root = ensure_dir(os.path.join(params.training_root, "logs"))
        self.cache_root = ensure_dir(os.path.join(params.training_root, "cache"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pos_num = params.pos_num
        self.neg_num = params.neg_num
        self.writer = SummaryWriter(self.logs_root)
        self.loaders = self._make_loaders()
        if not self.loaders:
            raise RuntimeError(f"No readable datasets for stage {stage}")
        self.model = _build_model(stage, params).to(self.device)
        n_params = sum(parameter.nelement() for parameter in self.model.parameters())
        print(f"Number of model parameters: {n_params}")
        self.frozen_keys = set()
        self._prepare_optimization()
        reference = self.spec["total_iter"]
        if reference not in self.loaders:
            reference = next(iter(self.loaders))
        self.total_iter = len(self.loaders[reference]["train"])
        self.acc_steps = len(self.loaders)
        print(f"stage {stage} epochs {params.epochs} datasets {list(self.loaders)} acc_steps {self.acc_steps}")

    def _make_loaders(self):
        stage_modalities = set(self.spec["modalities"])
        user = set()
        if self.params.l_enable:
            user.add("l")
        if self.params.c_enable:
            user.add("c")
        if self.params.r_enable:
            user.add("r")
        built = {}
        for name in self.spec["datasets"]:
            param = getattr(self.params, PARAMS[name])
            activate(param, _split_name(name, self.stage))
            effective = stage_modalities & SENSORS[name] & user
            if self.smoke_steps:
                ok, reason = _readable(param, effective)
                if not ok:
                    print(f"smoke skips {name}: {reason}")
                    continue
                estimate = _neg_index_bytes(param)
                limit = 1_000_000_000 if self.stage == "mm" else 3_000_000_000
                if estimate > limit:
                    print(f"smoke skips {name}: negative index is about {estimate / 1e9:.1f} GB")
                    continue
            built[name] = self._one_loader(name)
        return built

    def _one_loader(self, name):
        result = LOADERS[name]("train", self.params)
        if name == "nusc":
            train_loader, _, query_loader, val_loader, val_dataset = result
        else:
            train_loader, query_loader = result
            val_loader = None
            val_dataset = None
        return {"train": train_loader, "query": query_loader, "val": val_loader, "val_dataset": val_dataset}

    def _prepare_optimization(self):
        resume = os.environ.get("UNIMPR_RESUME", "0") == "1"
        checkpoint = None
        if self.stage == "mm":
            paths = (self.params.pretrain_c, self.params.pretrain_r, self.params.pretrain_l)
            for path in paths:
                if not path or not os.path.isfile(path):
                    raise FileNotFoundError(f"Missing unimodal checkpoint: {path}")
                state = _load_state(path)["state_dict"]
                if not resume:
                    incompatible = self.model.load_state_dict(state, strict=False)
                    print(f"loaded {path}: missing {len(incompatible.missing_keys)} unexpected {len(incompatible.unexpected_keys)}")
                self.frozen_keys.update(name for name in state.keys() if name in dict(self.model.named_parameters()))
            for name, parameter in self.model.named_parameters():
                if name in self.frozen_keys:
                    parameter.requires_grad = False
            self.model.l_bev_bank.requires_grad = False
        if resume:
            resume_filename = os.path.join(self.weights_root, f"{self.params.resume_epoch}.pth.tar")
            print(f"Resuming from {resume_filename}")
            checkpoint = _load_state(resume_filename)
            self.model.load_state_dict(checkpoint["state_dict"])
            starting_epoch = checkpoint["epoch"]
            if self.stage == "mm":
                for name, parameter in self.model.named_parameters():
                    if name in self.frozen_keys:
                        parameter.requires_grad = False
                self.model.l_bev_bank.requires_grad = False
        else:
            print("Training from scratch")
            starting_epoch = 0
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        self.optimizer = torch.optim.Adam(trainable, self.params.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.optimizer, step_size=1, gamma=0.8)
        if checkpoint is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.starting_epoch = starting_epoch

    def _cache_one(self, name, loader):
        print(f"Generating cache {name}")
        descriptors = []
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            for index, batch in enumerate(tqdm(loader)):
                descriptor = _forward(self.model, self.stage, batch, self.device)
                descriptors.extend(descriptor.detach().cpu().numpy())
                if self.smoke_steps and index + 1 >= self.smoke_steps:
                    break
        if was_training:
            self.model.train()
        path = os.path.join(self.cache_root, f"vec_cache_{name}.pickle")
        with open(path, "wb") as handle:
            pickle.dump(descriptors, handle)
        return path

    def _save(self, epoch):
        path = os.path.join(self.weights_root, f"{epoch}.pth.tar")
        torch.save(
            {
                "epoch": epoch,
                "state_dict": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
            },
            path,
        )
        print(f"wrote {path}")
        return path

    def _export_release(self):
        path = os.path.join(output_root(), "unimpr.pth.tar")
        ensure_dir(os.path.dirname(path))
        torch.save({"state_dict": self.model.state_dict()}, path)
        print(f"wrote {path}")

    def _check_multimodal(self, triplet, gate_loss, weighted):
        print(f"triplet {float(triplet):.6f} gate {float(gate_loss):.6f} weighted {float(weighted):.6f}")
        if self.model.l_bev_bank.requires_grad:
            raise RuntimeError("l_bev_bank must not require gradients")
        if os.environ.get("UNIMPR_MODALITY_DROPOUT", "0") in ("", "0", "0.0") and self.model.modality_dropout != 0.0:
            raise RuntimeError("modality dropout is enabled without UNIMPR_MODALITY_DROPOUT")
        optimizer_ids = {id(parameter) for group in self.optimizer.param_groups for parameter in group["params"]}
        if id(self.model.l_bev_bank) in optimizer_ids:
            raise RuntimeError("l_bev_bank is in the optimizer")
        for name, parameter in self.model.named_parameters():
            if name in self.frozen_keys or name == "l_bev_bank":
                if parameter.requires_grad:
                    raise RuntimeError(f"{name} should be frozen")
                if id(parameter) in optimizer_ids:
                    raise RuntimeError(f"{name} is in the optimizer")
                if parameter.grad is not None and torch.isfinite(parameter.grad).all() and float(parameter.grad.abs().sum()) > 0:
                    raise RuntimeError(f"{name} received a gradient")
        if float(triplet) > 1e-3 and float(weighted) > 0.1 * float(triplet):
            raise RuntimeError("MoE balance term is not small relative to the triplet loss")

    def do_train(self):
        checked = False
        for epoch in range(self.starting_epoch + 1, self.params.epochs + 1):
            print(f"Training epoch {epoch}")
            for name, bundle in self.loaders.items():
                cache_path = self._cache_one(name, bundle["query"])
                bundle["train"].dataset.update_latent_vectors(cache_path)
            order = [name for name in self.spec["datasets"] if name in self.loaders]
            zipped = zip(*[self.loaders[name]["train"] for name in order])
            query_num = np.zeros(self.acc_steps, dtype=np.float32)
            total_loss = np.zeros(self.acc_steps, dtype=np.float32)
            self.model.train()
            steps = 0
            for batch_idx, all_batches in enumerate(tqdm(zipped, total=self.total_iter)):
                self.optimizer.zero_grad()
                for acc_idx in range(self.acc_steps):
                    descriptors = _forward(self.model, self.stage, all_batches[acc_idx], self.device)
                    triplet = _triplet(
                        descriptors, self.params.batch_size, self.pos_num, self.neg_num, self.params.loss_margin
                    )
                    loss = triplet
                    if self.stage == "mm":
                        gate_loss = self.model.mm_encoder.layers[0].moe.gate.get_loss(clear=True)
                        if gate_loss is None:
                            raise RuntimeError("MoE balance loss was already cleared")
                        weighted = GATE_LOSS_WEIGHT * gate_loss
                        loss = triplet + weighted
                    if not torch.isfinite(loss):
                        raise ValueError("Loss of current batch is nan!")
                    loss.backward()
                    if self.stage == "mm" and not checked:
                        self._check_multimodal(triplet.detach(), gate_loss.detach(), weighted.detach())
                        checked = True
                    query_num[acc_idx] += 1
                    total_loss[acc_idx] += float(loss.detach())
                    self.writer.add_scalar(f"loss {acc_idx}", float(loss.detach()), (epoch - 1) * self.total_iter + batch_idx)
                self.optimizer.step()
                steps += 1
                if self.smoke_steps and steps >= self.smoke_steps:
                    break
            if steps == 0:
                raise RuntimeError("No optimizer steps were run")
            print("loss", total_loss / np.maximum(query_num, 1))
            self.scheduler.step()
            self._save(epoch)
            if self.smoke_steps:
                break
            if self.stage != "mm" and self.loaders.get("nusc", {}).get("val") is not None:
                self._validate(epoch)
        if self.stage == "mm":
            self._export_release()
        self.writer.close()

    def _validate(self, epoch):
        bundle = self.loaders["nusc"]
        dataset = bundle["val_dataset"]
        print("Evaluating")
        database = []
        queries = []
        self.model.eval()
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(bundle["val"])):
                descriptor = _forward(self.model, self.stage, batch, self.device)
                for row in range(descriptor.shape[0]):
                    vector = descriptor[row].detach().cpu().numpy()
                    if batch_idx * self.params.test_batch_size + row < dataset.num_db:
                        database.append(vector)
                    else:
                        queries.append(vector)
        import faiss
        queries = np.asarray(queries, dtype=np.float32)
        database = np.asarray(database, dtype=np.float32)
        index = faiss.IndexFlatL2(queries.shape[1])
        index.add(database)
        _, predictions = index.search(queries, 100)
        positives = dataset.get_positives()
        top_n = [1, 5, 10, 20, max(int(len(queries) * 0.01), 1)]
        hits = np.zeros(len(top_n))
        for query_index in range(len(queries)):
            truth = np.asarray(positives[query_index])
            if truth.size == 0:
                continue
            for rank, n in enumerate(top_n):
                if np.any(np.in1d(predictions[query_index, :n], truth)):
                    hits[rank:] += 1
                    break
        recall = hits / float(len(queries)) * 100.0
        print(f"Recall@1: {float(recall[0]):.2f}")
        self.writer.add_scalar("Recall@1", float(recall[0]), epoch)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=tuple(STAGES))
    args = parser.parse_args()
    seed = 0
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    params = ModelParamsFull()
    spec = STAGES[args.stage]
    params.epochs = spec["epochs"]
    params.learning_rate = spec["lr"]
    params.batch_size = spec["batch_size"]
    params.num_workers = spec["workers"]
    params.descriptor_dim = spec["descriptor_dim"]
    stage_modalities = set(spec["modalities"])
    params.l_enable = params.l_enable and "l" in stage_modalities
    params.c_enable = params.c_enable and "c" in stage_modalities
    params.r_enable = params.r_enable and "r" in stage_modalities
    smoke_steps = int(os.environ.get("UNIMPR_SMOKE_STEPS", "0"))
    if smoke_steps:
        params.num_workers = 0
        params.num_test_workers = 0
    trainer = Trainer(params, args.stage, smoke_steps)
    trainer.do_train()


if __name__ == "__main__":
    sys.maxsize = 3000
    main()

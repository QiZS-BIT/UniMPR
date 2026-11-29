import os
import random
from torch.utils.data import DataLoader, default_collate
from config.params_full import ModelParamsFull
from dataset.NuScenes.nuscenes_dataset import QueryDataset, TripletDataset


def _desc_dim(params):
    return getattr(params, "descriptor_dim", params.output_dim)


def make_dataloader(working_mode, params: ModelParamsFull):
    img_resize = tuple(getattr(params.nusc_param, "img_resize", (336, 336)))
    if working_mode == "train":
        train_dataset = TripletDataset(
            params.nusc_param.info_root,
            params.nusc_param.nusc_root,
            params.nusc_param.bev_dataset_root,
            params.nusc_param.database_index_list,
            params.nusc_param.train_query_index_list,
            params.pos_num,
            params.neg_num,
            params.nusc_param.neg_dist_threshold,
            params.nusc_param.pos_dist_threshold,
            _desc_dim(params),
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable,
            img_resize=img_resize,
        )
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=params.batch_size,
            shuffle=True,
            collate_fn=make_collate_fn(),
            num_workers=params.num_workers,
            pin_memory=True,
            drop_last=True,
        )
        train_query_dataset = QueryDataset(
            params.nusc_param.info_root,
            params.nusc_param.nusc_root,
            params.nusc_param.bev_dataset_root,
            params.nusc_param.database_index_list,
            params.nusc_param.train_query_index_list,
            params.nusc_param.gth_dist_threshold,
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable,
            img_resize=img_resize,
        )
        train_query_loader = DataLoader(
            dataset=train_query_dataset,
            batch_size=params.test_batch_size,
            shuffle=False,
            num_workers=params.num_test_workers,
            pin_memory=True,
        )
        if int(os.environ.get("UNIMPR_SMOKE_STEPS", "0")):
            return train_loader, None, train_query_loader, None, None
        val_query_dataset = QueryDataset(
            params.nusc_param.info_root[0:1],
            params.nusc_param.nusc_root,
            params.nusc_param.bev_dataset_root,
            params.nusc_param.database_index_list[0:1],
            params.nusc_param.val_query_index_list,
            params.nusc_param.gth_dist_threshold,
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable,
            img_resize=img_resize,
        )
        val_query_loader = DataLoader(
            dataset=val_query_dataset,
            batch_size=params.test_batch_size,
            shuffle=False,
            num_workers=params.num_test_workers,
            pin_memory=True,
        )
        return train_loader, None, train_query_loader, val_query_loader, val_query_dataset

    if working_mode == "test":
        test_dataset = QueryDataset(
            params.nusc_param.info_root[0:1],
            params.nusc_param.nusc_root,
            params.nusc_param.bev_dataset_root,
            params.nusc_param.database_index_list[0:1],
            params.nusc_param.test_query_index_list,
            params.nusc_param.gth_dist_threshold,
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable,
            img_resize=img_resize,
        )
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=params.test_batch_size,
            shuffle=False,
            num_workers=params.num_test_workers,
            pin_memory=True,
        )
        return test_loader, test_dataset
    raise ValueError(f"Unknown working mode {working_mode}")


def make_collate_fn():
    def collate_fn(batch):
        if None not in batch:
            return default_collate(batch)
        none_batch_idx = [ind for ind, value in enumerate(batch) if value is None]
        all_ind = list(range(len(batch)))
        alternate_batch_idx_list = [ind for ind in all_ind if ind not in none_batch_idx]
        if not alternate_batch_idx_list:
            raise RuntimeError("every sample in the batch failed to load")
        alternate_batch_idx = random.choices(alternate_batch_idx_list, k=len(none_batch_idx))
        for i in range(len(alternate_batch_idx)):
            batch[none_batch_idx[i]] = batch[alternate_batch_idx[i]]
        return default_collate(batch)
    return collate_fn

import random
from torch.utils.data import DataLoader, default_collate
from config.params_full import ModelParamsFull
from dataset.OxfordRadar.oxford_dataset import TripletDataset, QueryDataset


def make_dataloader(working_mode, params: ModelParamsFull):
    if working_mode == 'train':
        train_dataset = TripletDataset(
            params.oxford_param.info_root,
            params.oxford_param.bev_dataset_root,
            params.oxford_param.database_index_list,
            params.oxford_param.train_query_index_list,
            params.pos_num,
            params.neg_num,
            params.oxford_param.neg_dist_threshold,
            params.oxford_param.pos_dist_threshold,
            params.oxford_param.pos_rot_threshold,
            getattr(params, "descriptor_dim", params.output_dim),
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable
        )
        train_collate_fn = make_collate_fn()
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=params.batch_size,
            shuffle=True,
            collate_fn=train_collate_fn,
            num_workers=params.num_workers,
            pin_memory=True,
            drop_last=True
        )

        train_query_dataset = QueryDataset(
            params.oxford_param.info_root,
            params.oxford_param.bev_dataset_root,
            params.oxford_param.database_index_list,
            params.oxford_param.train_query_index_list,
            params.oxford_param.gth_dist_threshold,
            params.oxford_param.pos_rot_threshold,
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable
        )
        train_query_loader = DataLoader(
            dataset=train_query_dataset,
            batch_size=params.test_batch_size,
            shuffle=False,
            num_workers=params.num_test_workers,
            pin_memory=True
        )

        return train_loader, train_query_loader

    elif working_mode == 'test':
        test_dataset = QueryDataset(
            params.oxford_param.info_root,
            params.oxford_param.bev_dataset_root,
            params.oxford_param.database_index_list,
            params.oxford_param.test_query_index_list,
            params.oxford_param.gth_dist_threshold,
            params.oxford_param.pos_rot_threshold,
            l_enable=params.l_enable,
            c_enable=params.c_enable,
            r_enable=params.r_enable
        )
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=params.test_batch_size,
            shuffle=False,
            num_workers=params.num_test_workers,
            pin_memory=True
        )

        return test_loader, test_dataset


def make_collate_fn():
    def collate_fn(batch):
        if None not in batch:
            return default_collate(batch)
        else:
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

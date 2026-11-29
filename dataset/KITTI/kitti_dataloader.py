from torch.utils.data import DataLoader, default_collate
from config.params_full import ModelParamsFull
from dataset.KITTI.kitti_dataset import QueryDataset


def make_dataloader(working_mode, params: ModelParamsFull):
    if working_mode == 'train':
        raise NotImplementedError

    elif working_mode == 'test':
        test_dataset = QueryDataset(
            params.kitti_param.info_root,
            params.kitti_param.bev_dataset_root,
            params.kitti_param.test_query_index_list,
            params.kitti_param.gth_dist_threshold,
            l_enable=params.l_enable,
            c_enable=params.c_enable,
        )
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=params.num_test_workers,
            pin_memory=True
        )

        return test_loader, test_dataset


def make_collate_fn():
    def collate_fn(batch):
        return default_collate(batch)
    return collate_fn

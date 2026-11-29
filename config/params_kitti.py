import os

from config.paths import data_root, raw_root
from config.splits import DataSplit, activate, env_choice


class ModelParams:
    def __init__(self):
        self.kitti_root = raw_root("kitti", "/path/to/kitti")
        self.raw_root = self.kitti_root
        self.base_root = data_root("kitti")
        root = self.base_root

        test_splits = {}
        for seq in ("00", "02", "05"):
            test_splits[seq] = DataSplit(
                info=[os.path.join(root, "info", f"kitti_infos-{seq}.pkl")],
                bev=os.path.join(root, "bev", "mm_bev"),
                test_query=[os.path.join(root, "index", f"kitti_infos-{seq}_whole.npy")],
            )
        split_name = env_choice("UNIMPR_KITTI_TEST_SPLIT", "00", list(test_splits))
        self.splits = {"test": test_splits[split_name]}
        self.pos_dist_threshold = 9
        self.neg_dist_threshold = 12
        self.gth_dist_threshold = 9
        activate(self, "test")

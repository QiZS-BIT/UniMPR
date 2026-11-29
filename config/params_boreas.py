import os

from config.paths import data_root, raw_root
from config.splits import DataSplit, activate, env_choice


class ModelParams:
    def __init__(self):
        self.boreas_root = raw_root("boreas", "/path/to/boreas")
        self.raw_root = self.boreas_root
        self.base_root = data_root("boreas")
        root = self.base_root

        sequences = (
            "2021-04-29-15-55",
            "2021-09-14-20-00",
            "2021-11-16-14-10",
            "2021-01-26-11-22",
        )
        test_splits = {}
        for seq in sequences:
            test_splits[seq] = DataSplit(
                info=[os.path.join(root, "info", f"boreas_infos-{seq}.pkl")],
                bev=os.path.join(root, "bev", "mm_bev"),
                database=[os.path.join(root, "index", f"boreas_infos-{seq}_db.npy")],
                test_query=[os.path.join(root, "index", f"boreas_infos-{seq}_test_query.npy")],
            )
        split_name = env_choice("UNIMPR_BOREAS_TEST_SPLIT", "2021-04-29-15-55", list(test_splits))
        self.splits = {"test": test_splits[split_name]}
        self.pos_dist_threshold = 9
        self.neg_dist_threshold = 12
        self.gth_dist_threshold = 9
        self.pos_rot_threshold = 60
        activate(self, "test")

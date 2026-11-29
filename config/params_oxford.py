import os

from config.paths import data_root, raw_root
from config.splits import DataSplit, activate, env_choice

_TRAIN_SEQS = ("2019-01-11-13-24-51", "2019-01-11-14-37-14")


def _train(root, prefix, bev, yaw=False):
    yaw_suffix = "-yaw" if yaw else ""
    info_prefix = f"{prefix}_oxford_infos" if prefix else "oxford_infos"
    index_prefix = f"{prefix}_" if prefix else ""
    return DataSplit(
        info=[os.path.join(root, "info", f"{info_prefix}-{seq}.pkl") for seq in _TRAIN_SEQS],
        bev=os.path.join(root, "bev", bev),
        database=[
            os.path.join(root, "index", f"{index_prefix}oxford_infos-{seq}_db{yaw_suffix}.npy")
            for seq in _TRAIN_SEQS
        ],
        train_query=[
            os.path.join(root, "index", f"{index_prefix}oxford_infos-{seq}_train_query{yaw_suffix}.npy")
            for seq in _TRAIN_SEQS
        ],
    )


class ModelParams:
    def __init__(self):
        self.oxford_root = raw_root("oxford", "/path/to/oxford")
        self.raw_root = self.oxford_root
        self.base_root = data_root("oxford")
        root = self.base_root

        test_splits = {}
        for seq in ("2019-01-18-14-46-59", "2019-01-16-14-15-33"):
            test_splits[seq] = DataSplit(
                info=[os.path.join(root, "info", f"oxford_infos-{seq}.pkl")],
                bev=os.path.join(root, "bev", "mm_bev"),
                database=[os.path.join(root, "index", f"oxford_infos-{seq}_db.npy")],
                test_query=[os.path.join(root, "index", f"oxford_infos-{seq}_test_query.npy")],
            )
        split_name = env_choice("UNIMPR_OXFORD_TEST_SPLIT", "2019-01-18-14-46-59", list(test_splits))
        self.splits = {
            "train_l": _train(root, "l", "l_train_bev"),
            "train_c": _train(root, "c", "c_train_bev", yaw=True),
            "train_r": _train(root, "r", "r_train_bev"),
            "train_mm": _train(root, "", "mm_bev"),
            "test": test_splits[split_name],
        }
        self.pos_dist_threshold = 9
        self.neg_dist_threshold = 12
        self.gth_dist_threshold = 9
        self.pos_rot_threshold = 60
        activate(self, "test")

import os

from config.paths import data_root, raw_root
from config.splits import DataSplit, activate, env_choice


def _pair(root, prefix, bev):
    dates = ["2012-02-04", "2012-01-08"]
    info_prefix = f"{prefix}_nclt_infos" if prefix else "nclt_infos"
    index_prefix = f"{prefix}_" if prefix else ""
    return DataSplit(
        info=[os.path.join(root, "info", f"{info_prefix}-{date}.pkl") for date in dates],
        bev=os.path.join(root, "bev", bev),
        database=[os.path.join(root, "index", f"{index_prefix}{date}_db.npy") for date in dates],
        train_query=[os.path.join(root, "index", f"{index_prefix}{date}_train_query.npy") for date in dates],
    )


class ModelParams:
    def __init__(self):
        self.nclt_root = raw_root("nclt", "/path/to/nclt")
        self.raw_root = self.nclt_root
        self.base_root = data_root("nclt")
        root = self.base_root

        paired = DataSplit(
            info=[
                os.path.join(root, "info", "nclt_infos-2012-02-04.pkl"),
                os.path.join(root, "info", "nclt_infos-2012-01-08.pkl"),
            ],
            bev=os.path.join(root, "bev", "mm_bev"),
            database=[
                os.path.join(root, "index", "2012-02-04_db.npy"),
                os.path.join(root, "index", "2012-01-08_db.npy"),
            ],
            test_query=[
                os.path.join(root, "index", "2012-02-04_train_query.npy"),
                os.path.join(root, "index", "2012-01-08_train_query.npy"),
            ],
        )
        test_splits = {"2012-02-04": paired}
        for date in ("2012-06-15", "2012-09-28", "2013-02-23", "2013-04-05"):
            test_splits[date] = DataSplit(
                info=[os.path.join(root, "info", f"nclt_infos-{date}.pkl")],
                bev=os.path.join(root, "bev", "mm_bev"),
                database=[os.path.join(root, "index", f"{date}_db.npy")],
                test_query=[os.path.join(root, "index", f"{date}_test_query.npy")],
            )
        split_name = env_choice("UNIMPR_NCLT_TEST_SPLIT", "2012-02-04", list(test_splits))
        self.splits = {
            "train_l": _pair(root, "l", "l_train_bev"),
            "train_c": _pair(root, "c", "c_train_bev"),
            "train_mm": _pair(root, "", "mm_bev"),
            "test": test_splits[split_name],
        }
        self.pos_dist_threshold = 9
        self.neg_dist_threshold = 12
        self.gth_dist_threshold = 9
        activate(self, "test")

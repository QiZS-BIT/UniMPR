import os

from config.paths import data_root, raw_root
from config.splits import DataSplit, activate, env_choice


def _train_split(root, tag, infos, dbs, queries, bev):
    return DataSplit(
        info=[os.path.join(root, "info", name) for name in infos],
        bev=os.path.join(root, "bev", bev),
        database=[os.path.join(root, "index", name) for name in dbs],
        train_query=[os.path.join(root, "index", name) for name in queries],
    )


class ModelParams:
    def __init__(self):
        self.mulran_root = raw_root("mulran", "/path/to/mulran")
        self.raw_root = self.mulran_root
        self.base_root = data_root("mulran")
        root = self.base_root

        test_splits = {}
        for name, info, db, query in (
            ("sejong", "mulran_infos-sejong.pkl", "sejong_test_db.npy", "sejong_test_query.npy"),
            ("riverside", "mulran_infos-riverside.pkl", "riverside_test_db.npy", "riverside_test_query.npy"),
            ("dcc", "mulran_infos-dcc.pkl", "dcc_test_db.npy", "dcc_test_query.npy"),
        ):
            test_splits[name] = DataSplit(
                info=[os.path.join(root, "info", info)],
                bev=os.path.join(root, "bev", "mm_bev"),
                database=[os.path.join(root, "index", db)],
                test_query=[os.path.join(root, "index", query)],
            )
        split_name = env_choice("UNIMPR_MULRAN_TEST_SPLIT", "sejong", list(test_splits))
        self.splits = {
            "train_l": _train_split(
                root, "l",
                ["l_mulran_infos-sejong.pkl", "l_mulran_infos-kaist.pkl"],
                ["l_sejong_db.npy", "l_kaist_db.npy"],
                ["l_sejong_train_query.npy", "l_kaist_train_query.npy"],
                "l_train_bev",
            ),
            "train_r": _train_split(
                root, "r",
                ["r_mulran_infos-sejong.pkl", "r_mulran_infos-kaist.pkl"],
                ["r_sejong_db.npy", "r_kaist_db.npy"],
                ["r_sejong_train_query.npy", "r_kaist_train_query.npy"],
                "r_train_bev",
            ),
            "train_mm": _train_split(
                root, "mm",
                ["mulran_infos-sejong.pkl", "mulran_infos-kaist.pkl"],
                ["sejong_db.npy", "kaist_db.npy"],
                ["sejong_train_query.npy", "kaist_train_query.npy"],
                "mm_bev",
            ),
            "test": test_splits[split_name],
        }
        self.pos_dist_threshold = 9
        self.neg_dist_threshold = 12
        self.gth_dist_threshold = 9
        activate(self, "test")

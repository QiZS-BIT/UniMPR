import os

from config.paths import data_root, raw_root
from config.splits import DataSplit, activate, env_choice


class ModelParams:
    def __init__(self):
        self.nusc_root = raw_root("nusc", "/path/to/nuscenes")
        self.raw_root = self.nusc_root
        self.base_root = data_root("nusc")
        root = self.base_root

        train = DataSplit(
            info=[
                os.path.join(root, "info", "nuscenes_infos-bs.pkl"),
                os.path.join(root, "info", "nuscenes_infos-shv.pkl"),
            ],
            bev=os.path.join(root, "bev", "bs_shv_bev"),
            database=[
                os.path.join(root, "index", "bs_db.npy"),
                os.path.join(root, "index", "shv_db.npy"),
            ],
            train_query=[
                os.path.join(root, "index", "bs_train_query.npy"),
                os.path.join(root, "index", "shv_train_query.npy"),
            ],
            val_query=[os.path.join(root, "index", "bs_test_query.npy")],
            img_resize=(224, 224),
        )

        test_bev = os.path.join(root, "bev", "mm_bev")
        test_splits = {
            "bs": DataSplit(
                info=[os.path.join(root, "info", "nuscenes_infos-bs.pkl")],
                bev=test_bev,
                database=[os.path.join(root, "index", "bs_db.npy")],
                test_query=[os.path.join(root, "index", "bs_test_query.npy")],
                img_resize=(336, 336),
            ),
            "son": DataSplit(
                info=[os.path.join(root, "info", "nuscenes_infos-son.pkl")],
                bev=test_bev,
                database=[os.path.join(root, "index", "son_db.npy")],
                test_query=[os.path.join(root, "index", "son_test_query.npy")],
                img_resize=(336, 336),
            ),
            "sq": DataSplit(
                info=[os.path.join(root, "info", "nuscenes_infos-sq.pkl")],
                bev=test_bev,
                database=[os.path.join(root, "index", "sq_db.npy")],
                test_query=[os.path.join(root, "index", "sq_test_query.npy")],
                img_resize=(336, 336),
            ),
        }
        split_name = env_choice("UNIMPR_NUSC_TEST_SPLIT", "bs", list(test_splits))
        self.splits = {"train": train, "test": test_splits[split_name]}
        self.pos_dist_threshold = 9
        self.neg_dist_threshold = 12
        self.gth_dist_threshold = 9
        self.img_resize = (336, 336)
        activate(self, "test")

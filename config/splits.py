import os


class DataSplit:
    def __init__(self, info, bev, database=None, train_query=None, test_query=None, val_query=None, img_resize=None):
        self.info = list(info)
        self.bev = bev
        self.database = list(database or [])
        self.train_query = list(train_query or [])
        self.test_query = list(test_query or [])
        self.val_query = list(val_query or [])
        self.img_resize = img_resize


def apply_split(param, split):
    param.info_root = split.info
    param.bev_dataset_root = split.bev
    param.database_index_list = split.database
    param.train_query_index_list = split.train_query
    param.test_query_index_list = split.test_query
    param.val_query_index_list = split.val_query
    if split.img_resize is not None:
        param.img_resize = split.img_resize


def activate(param, name):
    splits = param.splits
    if name not in splits:
        if name.startswith("train_") and "train" in splits:
            name = "train"
        else:
            valid = ", ".join(sorted(splits))
            raise KeyError(f"Unknown split '{name}'. Valid values: {valid}")
    apply_split(param, splits[name])
    param.active_split = name


def env_choice(env_name, default, choices):
    value = os.environ.get(env_name, default)
    if value not in choices:
        valid = ", ".join(choices)
        raise ValueError(f"Unknown {env_name} '{value}'. Valid values: {valid}")
    return value

import os


def repo_root():
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def env_path(name, default):
    value = os.environ.get(name)
    if value:
        return os.path.expanduser(value)
    return default


def data_root(dataset_name):
    env_name = f"UNIMPR_{dataset_name.upper()}_DATA"
    default = os.path.join(os.path.expanduser("~"), "UniMPR_data", dataset_name)
    return env_path(env_name, default)


def raw_root(dataset_name, default):
    env_name = f"UNIMPR_{dataset_name.upper()}_RAW"
    return env_path(env_name, default)


def output_root():
    return env_path("UNIMPR_OUTPUT_ROOT", os.path.join(repo_root(), "outputs"))


def prep_selected(*names):
    """Whether a preparation block should run.

    Leave UNIMPR_PREP_SPLIT empty to build every sequence. The NCLT
    evaluation named 2012-02-04 also needs 2012-01-08.
    """
    raw = os.environ.get("UNIMPR_PREP_SPLIT", "").strip()
    if not raw:
        return True
    wanted = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        wanted.add(part)
        if part == "2012-02-04":
            wanted.add("2012-01-08")
    return bool(wanted.intersection(names))


DINOV3_HUB = "facebookresearch/dinov3:ffb4bb89c6558ca3244655c25a3955d01788b732"
DINOV3_VITS16_URL = (
    "https://dl.fbaipublicfiles.com/dinov3/"
    "dinov3_vits16/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
)


def dinov3_weights():
    return env_path("UNIMPR_DINOV3_WEIGHTS", DINOV3_VITS16_URL)


def load_dinov3_vits16(pretrained):
    """Load ViT-S/16 from the official DINOv3 repository.

    ``hubconf.py`` also imports the segmentation extra, which needs a newer
    PyTorch than 2.1, so the backbone entry point is imported directly.
    ``pretrained=True`` downloads the LVD-1689M weights from Meta. This
    repository does not ship that file.
    """
    import sys
    import torch

    repo_dir = torch.hub._get_cache_or_reload(
        DINOV3_HUB,
        force_reload=False,
        trust_repo=True,
        calling_fn="load",
        verbose=True,
        skip_validation=True,
    )
    if repo_dir not in sys.path:
        sys.path.insert(0, repo_dir)
    config = torch._dynamo.config
    key = "accumulated_cache_size_limit"
    allowed = getattr(config, "_allowed_keys", None)
    if allowed is not None and key not in allowed:
        allowed.add(key)
        config._config.setdefault(key, 1024)
        config._default.setdefault(key, 1024)
    from dinov3.hub.backbones import dinov3_vits16

    if pretrained:
        return dinov3_vits16(weights=dinov3_weights())
    return dinov3_vits16(pretrained=False)


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path

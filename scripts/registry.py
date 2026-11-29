"""Fixed training schedule. These epoch counts are the released recipe."""

LIDAR_EPOCHS = 4
RADAR_EPOCHS = 11
CAMERA_EPOCHS = 6
MULTIMODAL_EPOCHS = 8

LIDAR_LR = 5e-5
RADAR_LR = 5e-5
CAMERA_LR = 3e-5
MULTIMODAL_LR = 5e-5

LIDAR_BATCH = 8
RADAR_BATCH = 8
CAMERA_BATCH = 4
MULTIMODAL_BATCH = 8

LIDAR_WORKERS = 1
RADAR_WORKERS = 1
CAMERA_WORKERS = 4
MULTIMODAL_WORKERS = 1

GATE_LOSS_WEIGHT = 1e-4

FUSION_DIM = 1024
UNIMODAL_DIM = 256

STAGES = {
    "l": dict(
        name="lidar",
        epochs=LIDAR_EPOCHS,
        lr=LIDAR_LR,
        batch_size=LIDAR_BATCH,
        workers=LIDAR_WORKERS,
        modalities=("l",),
        datasets=("nusc", "mulran", "nclt", "oxford"),
        total_iter="mulran",
        descriptor_dim=UNIMODAL_DIM,
    ),
    "r": dict(
        name="radar",
        epochs=RADAR_EPOCHS,
        lr=RADAR_LR,
        batch_size=RADAR_BATCH,
        workers=RADAR_WORKERS,
        modalities=("r",),
        datasets=("nusc", "mulran", "oxford"),
        total_iter="nusc",
        descriptor_dim=UNIMODAL_DIM,
    ),
    "c": dict(
        name="camera",
        epochs=CAMERA_EPOCHS,
        lr=CAMERA_LR,
        batch_size=CAMERA_BATCH,
        workers=CAMERA_WORKERS,
        modalities=("c",),
        datasets=("nusc", "nclt", "oxford"),
        total_iter="nusc",
        descriptor_dim=UNIMODAL_DIM,
    ),
    "mm": dict(
        name="multimodal",
        epochs=MULTIMODAL_EPOCHS,
        lr=MULTIMODAL_LR,
        batch_size=MULTIMODAL_BATCH,
        workers=MULTIMODAL_WORKERS,
        modalities=("l", "c", "r"),
        datasets=("nusc", "mulran", "nclt", "oxford"),
        total_iter="nusc",
        descriptor_dim=FUSION_DIM,
    ),
}

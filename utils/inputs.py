def prepare_inputs(batch, device):
    """Move a collated batch to `device`. A missing modality is a 1-D tensor and stays on CPU."""
    if batch["image"].ndim != 1:
        image = batch["image"].to(device)
        lidar = batch["lidar"].to(device)
        meta = {key: value.to(device) for key, value in batch["img_metas"].items()}
    else:
        image = batch["image"]
        lidar = batch["lidar"]
        meta = batch["img_metas"]
    if batch["lidar_bev"].ndim != 1:
        lidar_bev = batch["lidar_bev"].to(device)
    else:
        lidar_bev = batch["lidar_bev"]
    if batch["radar_bev"].ndim != 1:
        radar_bev = batch["radar_bev"].to(device)
    else:
        radar_bev = batch["radar_bev"]
    return image, lidar, meta, lidar_bev, radar_bev

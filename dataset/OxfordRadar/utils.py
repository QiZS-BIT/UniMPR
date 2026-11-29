import cv2
import math
import torch
import numpy as np
from torchvision.transforms import transforms
from PIL import Image


def find_nearest_ndx(ts, timestamps):
    ndx = np.searchsorted(timestamps, ts)
    if ndx == 0:
        return ndx
    elif ndx == len(timestamps):
        return ndx - 1
    else:
        assert timestamps[ndx-1] <= ts <= timestamps[ndx]
        if ts - timestamps[ndx-1] < timestamps[ndx] - ts:
            return ndx - 1
        else:
            return ndx


def load_radar_polar_pool(file_pathname, w=225, h=50):
    radar_img = cv2.imread(file_pathname, 0).transpose(1, 0)[:1826, :]
    radar_img = radar_img.astype(np.float32)
    radar_img = radar_img[np.newaxis, :, :]
    radar_img = torch.from_numpy(radar_img)
    radar_img = radar_img.unsqueeze(0)

    img_transforms = transforms.Compose([transforms.Resize((h, w))])

    downsampled_radar_img = img_transforms(radar_img)

    downsampled_radar_img = downsampled_radar_img.squeeze(0).squeeze(0).numpy().astype(np.uint8)

    # downsampled_radar_img[downsampled_radar_img < 60] = 0
    return downsampled_radar_img


def polar_bev_to_cart_bev(polar_img):
    range_size, theta_size = polar_img.shape
    r = np.arange(1, range_size + 1)
    t = np.arange(theta_size)
    angle = t * 2 * math.pi / theta_size
    R, T = np.meshgrid(r, angle, indexing='ij')
    x_coords = range_size - R * np.cos(T)
    y_coords = range_size + R * np.sin(T)
    x_indices = np.floor(x_coords).astype(int)
    y_indices = np.floor(y_coords).astype(int)
    cart_size = 2 * range_size
    cart_img = np.zeros((cart_size, cart_size), dtype=np.float32)
    cart_img[x_indices, y_indices] = polar_img
    cart_img = np.rot90(cart_img, k=-1)
    return cart_img


def load_pc(file_pathname):
    pc = np.fromfile(file_pathname, dtype=np.float32)
    pc = np.reshape(pc, (4, -1)).transpose(1, 0)[:, :3]

    mask = np.all(np.isclose(pc, 0.), axis=1)
    pc = pc[~mask]

    dist_mask = np.linalg.norm(pc[:, :3], 2, axis=1) < 80.0
    pc = pc[dist_mask]

    mask = pc[:, 2] < 1.0
    pc = pc[mask]

    transformation_matrix = np.array([[-1., 0., 0., 0.1],
                                      [0, -1, 0, -0.47],
                                      [0., 0., 1., 0.28],
                                      [0., 0., 0., 1.]])
    pc = transformation_matrix.dot(np.concatenate([pc, np.ones_like(pc[:, 0:1])], axis=-1).T).T[:, :3]
    return pc


def filter_by_yaw(pos_index_array, query_index_n_pos, database_index_n_pos, angle_threshold):
    angle_threshold = angle_threshold * np.pi / 180
    filtered_pos_index_array = []

    for i in range(len(pos_index_array)):
        query_yaw = query_index_n_pos[i, 3]
        candidate_indices = pos_index_array[i]

        if len(candidate_indices) == 0:
            filtered_pos_index_array.append(np.array([], dtype=int))
            continue

        candidate_yaws = database_index_n_pos[candidate_indices, 3]

        angle_diffs = np.abs(query_yaw - candidate_yaws)
        min_angles = np.minimum(angle_diffs, 2 * np.pi - angle_diffs)

        valid_mask = min_angles < angle_threshold
        filtered_indices = candidate_indices[valid_mask]

        filtered_pos_index_array.append(filtered_indices)
    return np.array(filtered_pos_index_array, dtype=object)

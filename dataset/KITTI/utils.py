import cv2
from PIL import Image
import numpy as np
from torchvision.transforms import transforms
import torch


def load_poses(pose_path):
    """ Load ground truth poses (T_w_cam0) from file.
        Args:
          pose_path: (Complete) filename for the pose file
        Returns:
          A numpy array of size nx4x4 with n poses as 4x4 transformation
          matrices
    """
    poses = []
    try:
        if '.txt' in pose_path:
            with open(pose_path, 'r') as f:
                lines = f.readlines()
                for line in lines:
                    T_w_cam0 = np.fromstring(line, dtype=float, sep=' ')
                    T_w_cam0 = T_w_cam0.reshape(3, 4)
                    T_w_cam0 = np.vstack((T_w_cam0, [0, 0, 0, 1]))
                    poses.append(T_w_cam0)
        else:
            poses = np.load(pose_path)['arr_0']

    except FileNotFoundError:
        print('Ground truth poses are not avaialble.')

    return np.array(poses)


def load_lidar_kitti(lidar_path):
    current_vertex = np.fromfile(lidar_path, dtype=np.float32)
    current_vertex = current_vertex.reshape((-1, 4))[:, :3]
    return current_vertex


def polar_to_cartesian(r, theta):
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    return x, y


def cartesian_to_polar(x, y):
    r = np.sqrt(x ** 2 + y ** 2)
    theta = np.arctan2(y, x)
    return r, theta


def load_pc(file_pathname):
    pc = np.fromfile(file_pathname, dtype=np.float32)
    pc = np.reshape(pc, (-1, 4))
    pc = pc[:, :3]

    mask = np.all(np.isclose(pc, 0.), axis=1)
    pc = pc[~mask]

    dist_mask = np.linalg.norm(pc[:, :3], 2, axis=1) < 80.0
    pc = pc[dist_mask]

    mask = pc[:, 2] > -0.9
    pc = pc[mask]
    return pc

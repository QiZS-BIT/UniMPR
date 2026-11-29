import os
import sys
_here = os.path.abspath(os.path.dirname(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isfile(os.path.join(_root, "config", "paths.py")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, _root)
from config.paths import data_root as preprocessed_root, prep_selected, raw_root

import copy
import os
import pickle
import cv2
import open3d as o3d
import numpy as np
from dataset.KITTI.utils import load_pc
from tqdm import tqdm


def lidar_polar_bev_projection(pcl_input, measure_range, resolution, w=900, h=200):
    pcl_input_pc = o3d.geometry.PointCloud()
    pcl_input_pc.points = o3d.utility.Vector3dVector(pcl_input)
    pcl_input_pc = pcl_input_pc.voxel_down_sample(voxel_size=resolution)
    pcl_input_np = np.asarray(pcl_input_pc.points)

    mat_global_image = np.zeros((h, w), dtype=np.uint8)

    yaw = -np.arctan2(pcl_input_np[:, 1], pcl_input_np[:, 0])
    scan_r = np.linalg.norm(pcl_input_np[:, :2], axis=1)

    w_ind = np.floor((0.5 * (yaw / np.pi + 1.0)) * w).astype(int)
    h_ind = np.floor(scan_r / measure_range * h).astype(int)

    valid_mask = (w_ind >= 0) & (w_ind < w) & (h_ind >= 0) & (h_ind < h)

    valid_w_ind = w_ind[valid_mask]
    valid_h_ind = h_ind[valid_mask]

    np.add.at(mat_global_image, (valid_h_ind, valid_w_ind), 1)
    mat_global_image = np.clip(mat_global_image, 0, 10)

    mat_global_image = mat_global_image * 10

    mat_global_image[np.where(mat_global_image > 255)] = 255
    mat_global_image = mat_global_image / np.max(mat_global_image) * 255

    return mat_global_image


def lidar_polar_bev_projection_height(pcl_input, measure_range, resolution, w=900, h=200):
    pcl_input_pc = o3d.geometry.PointCloud()
    pcl_input_pc.points = o3d.utility.Vector3dVector(pcl_input)
    pcl_input_pc = pcl_input_pc.voxel_down_sample(voxel_size=resolution)
    pcl_input_np = np.asarray(pcl_input_pc.points)

    mat_global_image = np.zeros((h, w), dtype=np.uint8)

    for i in range(pcl_input_np.shape[0]):
        depth = np.linalg.norm(pcl_input_np[i, :3], 2)
        yaw = -np.arctan2(pcl_input_np[i, 1], pcl_input_np[i, 0])
        pitch = np.arcsin(pcl_input_np[i, 2] / depth)
        scan_r = depth * np.cos(pitch)
        cur_height = pcl_input_np[i, 2]
        w_ind = np.floor((0.5 * (yaw / np.pi + 1.0)) * w).astype(int)
        h_ind = np.floor(scan_r / measure_range * h).astype(int)
        if w_ind < 0 or w_ind >= w or h_ind < 0 or h_ind >= h:
            continue
        if mat_global_image[h_ind, w_ind] < cur_height:
            mat_global_image[h_ind, w_ind] = cur_height

    mat_global_image = mat_global_image * 10

    mat_global_image[np.where(mat_global_image > 255)] = 255
    mat_global_image = mat_global_image / np.max(mat_global_image) * 255

    return mat_global_image


def gen_bev(bev_fileroot, info_filepath, bs_whole):
    if not os.path.exists(bev_fileroot):
        os.makedirs(bev_fileroot)
    lidar_bev_root = os.path.join(bev_fileroot, 'lidar')
    if not os.path.exists(lidar_bev_root):
        os.makedirs(lidar_bev_root)

    with open(info_filepath, 'rb') as f:
        infos = pickle.load(f)

    for i in tqdm(range(0, bs_whole.shape[0])):
        cur_ind = bs_whole[i][0]
        cur_info = infos[int(cur_ind)]

        lidar_filename = cur_info['lidar_infos']['LIDAR_TOP']['filename']
        lidar_pcd = load_pc(lidar_filename)
        l_bev_img = lidar_polar_bev_projection(lidar_pcd, 80.0, 0.4, 900, 200)
        filename_l = os.path.basename(cur_info['lidar_infos']['LIDAR_TOP']['filename']).split('.')[0] + '_' + cur_info['sequence_name'] + '.png'
        cv2.imwrite(os.path.join(lidar_bev_root, filename_l), l_bev_img)


if __name__ == '__main__':
    dataset_root = preprocessed_root("kitti")

    bev_root = os.path.join(dataset_root, 'bev', 'mm_bev')
    if prep_selected("00"):
        infos_path = os.path.join(dataset_root, 'info', 'kitti_infos-00.pkl')
        whole_ind_root = os.path.join(dataset_root, 'index', 'kitti_infos-00_whole.npy')
        ind_whole = np.load(whole_ind_root)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("02"):
        infos_path = os.path.join(dataset_root, 'info', 'kitti_infos-02.pkl')
        whole_ind_root = os.path.join(dataset_root, 'index', 'kitti_infos-02_whole.npy')
        ind_whole = np.load(whole_ind_root)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("05"):
        infos_path = os.path.join(dataset_root, 'info', 'kitti_infos-05.pkl')
        whole_ind_root = os.path.join(dataset_root, 'index', 'kitti_infos-05_whole.npy')
        ind_whole = np.load(whole_ind_root)
        gen_bev(bev_root, infos_path, ind_whole)

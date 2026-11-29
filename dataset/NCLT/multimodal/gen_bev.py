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
from dataset.NCLT.utils import load_pc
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


def getBEV(all_points, bev_size=400, downsample=False):
    if downsample:
        all_points_pc = o3d.geometry.PointCloud()
        all_points_pc.points = o3d.utility.Vector3dVector(all_points)
        all_points_pc = all_points_pc.voxel_down_sample(voxel_size=0.4)
        all_points = np.asarray(all_points_pc.points)
    else:
        all_points = np.asarray(all_points)
    x_min, y_min = -80, -80
    resolution = 160.0 / bev_size
    mat_global_image = np.zeros((bev_size, bev_size), dtype=np.uint8)
    x_indices = np.floor((all_points[:, 1] - y_min) / resolution).astype(int)
    y_indices = np.floor((all_points[:, 0] - x_min) / resolution).astype(int)
    valid_mask = (x_indices >= 0) & (x_indices < bev_size) & (y_indices >= 0) & (y_indices < bev_size)
    valid_x_ind = x_indices[valid_mask]
    valid_y_ind = y_indices[valid_mask]
    np.add.at(mat_global_image, (valid_x_ind, valid_y_ind), 1)
    mat_global_image = np.clip(mat_global_image, 0, 10)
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

        # l_bev_img = lidar_polar_bev_projection(lidar_pcd, 80.0, 0.4, 900, 200)
        l_bev_img = lidar_polar_bev_projection(lidar_pcd, 80.0, 0.4, 900, 200)
        # l_bev_img = getBEV(lidar_pcd, 400, True)

        filename_l = os.path.basename(cur_info['lidar_infos']['LIDAR_TOP']['filename']).split('.')[0] + '.png'
        cv2.imwrite(os.path.join(lidar_bev_root, filename_l), l_bev_img)


if __name__ == '__main__':
    dataset_root = preprocessed_root("nclt")

    bev_root = os.path.join(dataset_root, 'bev', 'mm_bev')
    if prep_selected("2012-02-04"):
        infos_path = os.path.join(dataset_root, 'info', 'nclt_infos-2012-02-04.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', '2012-02-04_db.npy')
        train_query_ind_root = os.path.join(dataset_root, 'index', '2012-02-04_train_query.npy')
        ind_db = np.load(db_ind_root)
        ind_train_query = np.load(train_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_train_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("2012-01-08"):
        infos_path = os.path.join(dataset_root, 'info', 'nclt_infos-2012-01-08.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', '2012-01-08_db.npy')
        train_query_ind_root = os.path.join(dataset_root, 'index', '2012-01-08_train_query.npy')
        ind_db = np.load(db_ind_root)
        ind_train_query = np.load(train_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_train_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("2012-06-15"):
        infos_path = os.path.join(dataset_root, 'info', 'nclt_infos-2012-06-15.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', '2012-06-15_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', '2012-06-15_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("2012-09-28"):
        infos_path = os.path.join(dataset_root, 'info', 'nclt_infos-2012-09-28.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', '2012-09-28_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', '2012-09-28_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("2013-02-23"):
        infos_path = os.path.join(dataset_root, 'info', 'nclt_infos-2013-02-23.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', '2013-02-23_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', '2013-02-23_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole)

    if prep_selected("2013-04-05"):
        infos_path = os.path.join(dataset_root, 'info', 'nclt_infos-2013-04-05.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', '2013-04-05_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', '2013-04-05_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole)

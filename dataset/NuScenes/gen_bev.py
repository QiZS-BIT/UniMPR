import os
import sys
_here = os.path.abspath(os.path.dirname(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isfile(os.path.join(_root, "config", "paths.py")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, _root)
from config.paths import data_root as preprocessed_root, prep_selected, raw_root

import os
import pickle
import cv2
import open3d as o3d
import numpy as np
from dataset.NuScenes.utils import process_radar_pcd, process_lidar_pcd
from nuscenes.nuscenes import NuScenes
from tqdm import tqdm


def radar_polar_bev_projection(pcl_input, measure_range, w=225, h=50):
    mat_global_image = np.zeros((h, w), dtype=np.uint8)

    yaw = -np.arctan2(pcl_input[:, 1], pcl_input[:, 0])
    scan_r = np.linalg.norm(pcl_input[:, :2], axis=1)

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


def gen_bev(bev_fileroot, info_filepath, bs_whole, nusc_trainval, nusc_test):
    if not os.path.exists(bev_fileroot):
        os.makedirs(bev_fileroot)
    lidar_bev_root = os.path.join(bev_fileroot, 'lidar')
    if not os.path.exists(lidar_bev_root):
        os.makedirs(lidar_bev_root)
    radar_bev_root = os.path.join(bev_fileroot, 'radar')
    if not os.path.exists(radar_bev_root):
        os.makedirs(radar_bev_root)

    with open(info_filepath, 'rb') as f:
        infos = pickle.load(f)

    for i in tqdm(range(0, bs_whole.shape[0])):
        cur_ind = bs_whole[i][0]
        cur_info = infos[int(cur_ind)]
        token = cur_info['sample_token']
        is_trainval = cur_info['is_trainval']
        print(f'---------------> Generating dataset of {i} th sample: {token}')

        if is_trainval:
            current_sample = nusc_trainval.get('sample', token)
            radar_pcd = process_radar_pcd(nusc_trainval, current_sample, 7)
            lidar_pcd = process_lidar_pcd(nusc_trainval, current_sample)
        else:
            current_sample = nusc_test.get('sample', token)
            radar_pcd = process_radar_pcd(nusc_test, current_sample, 7)
            lidar_pcd = process_lidar_pcd(nusc_test, current_sample)

        ground_mask = lidar_pcd[:, 2] > -1.0
        lidar_pcd = lidar_pcd[ground_mask]
        dist_mask = np.linalg.norm(lidar_pcd[:, :3], 2, axis=1) < 80.0
        lidar_pcd = lidar_pcd[dist_mask]

        l_bev_img = lidar_polar_bev_projection(lidar_pcd, 80.0, 0.4, 900, 200)
        r_bev_img = radar_polar_bev_projection(radar_pcd, 160.0, 225, 100)[:50, :]

        filename_l = os.path.basename(cur_info['lidar_infos']['LIDAR_TOP']['filename']).split('.')[0] + '.png'
        cv2.imwrite(os.path.join(lidar_bev_root, filename_l), l_bev_img)
        filename_r_img = os.path.basename(cur_info['lidar_infos']['LIDAR_TOP']['filename']).split('.')[0] + '.png'
        cv2.imwrite(os.path.join(radar_bev_root, filename_r_img), r_bev_img)


if __name__ == '__main__':
    dataset_root = preprocessed_root("nusc")
    nuscenes_root = raw_root("nusc", "/path/to/nuscenes")
    nuscenes_trainval = NuScenes(version='v1.0-trainval', dataroot=nuscenes_root, verbose=True)
    nuscenes_test = NuScenes(version='v1.0-test', dataroot=nuscenes_root, verbose=True)

    bev_root = os.path.join(dataset_root, 'bev', 'mm_bev')
    if prep_selected("bs"):
        infos_path = os.path.join(dataset_root, 'info', 'nuscenes_infos-bs.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', 'bs_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', 'bs_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole, nuscenes_trainval, nuscenes_test)

    if prep_selected("son"):
        infos_path = os.path.join(dataset_root, 'info', 'nuscenes_infos-son.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', 'son_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', 'son_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole, nuscenes_trainval, nuscenes_test)

    if prep_selected("sq"):
        infos_path = os.path.join(dataset_root, 'info', 'nuscenes_infos-sq.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', 'sq_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', 'sq_test_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole, nuscenes_trainval, nuscenes_test)

    if prep_selected("shv"):
        infos_path = os.path.join(dataset_root, 'info', 'nuscenes_infos-shv.pkl')
        db_ind_root = os.path.join(dataset_root, 'index', 'shv_db.npy')
        test_query_ind_root = os.path.join(dataset_root, 'index', 'shv_train_query.npy')
        ind_db = np.load(db_ind_root)
        ind_test_query = np.load(test_query_ind_root)
        ind_whole = np.concatenate([ind_db, ind_test_query], axis=0)
        gen_bev(bev_root, infos_path, ind_whole, nuscenes_trainval, nuscenes_test)

    if prep_selected("bs_shv"):
        train_bev_root = os.path.join(dataset_root, 'bev', 'bs_shv_bev')
        for info_name, db_name, query_name in (
            ('nuscenes_infos-bs.pkl', 'bs_db.npy', 'bs_train_query.npy'),
            ('nuscenes_infos-shv.pkl', 'shv_db.npy', 'shv_train_query.npy'),
        ):
            infos_path = os.path.join(dataset_root, 'info', info_name)
            ind_db = np.load(os.path.join(dataset_root, 'index', db_name))
            ind_query = np.load(os.path.join(dataset_root, 'index', query_name))
            ind_whole = np.concatenate([ind_db, ind_query], axis=0)
            gen_bev(train_bev_root, infos_path, ind_whole, nuscenes_trainval, nuscenes_test)

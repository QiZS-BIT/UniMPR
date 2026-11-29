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
import numpy as np
import pickle
from dataset.KITTI.utils import load_poses


def gen_info_sequence(sequence_name, poses_file, lidar_filepath, cam_filepath):
    infos = list()

    poses = load_poses(poses_file)

    seq_len = poses.shape[0]
    for sample_idx in range(0, seq_len):
        info = dict()
        info['sequence_name'] = sequence_name
        info['sample_idx'] = sample_idx
        lidar_names = ['LIDAR_TOP']
        cam_names = ['CAM_2']
        lidar_infos = dict()
        cam_infos = dict()

        for lidar_name in lidar_names:
            lidar_info = dict()
            lidar_info['ego_pose'] = poses[sample_idx]
            lidar_info['filename'] = os.path.join(lidar_filepath, str(sample_idx).zfill(6) + '.bin')
            lidar_infos[lidar_name] = lidar_info

        for cam_name in cam_names:
            cam_info = dict()
            cam_info['ego_pose'] = poses[sample_idx]
            cam_info['filename'] = os.path.join(cam_filepath, str(sample_idx).zfill(6) + '.png')
            cam_infos[cam_name] = cam_info

        info['lidar_infos'] = lidar_infos
        info['cam_infos'] = cam_infos
        infos.append(info)

    return infos


def gen_info(dataset_root, sequence):
    all_infos = list()
    sequence_path = os.path.join(dataset_root, 'sequences', sequence)
    assert os.path.exists(sequence_path), f'Cannot access sequence: {sequence_path}'
    sequence_path = str(sequence_path)

    pose_file = os.path.join(sequence_path, sequence + '_refined.txt')
    assert os.path.exists(pose_file), f'Cannot access global pose file: {pose_file}'

    rel_cam_path = os.path.join(sequence_path, 'image_2')
    cam_path = os.path.join(dataset_root, rel_cam_path)
    assert os.path.exists(cam_path), f'Cannot access images: {cam_path}'

    rel_lidar_path = os.path.join(sequence_path, 'velodyne')
    assert os.path.exists(rel_lidar_path), f'Cannot access lidar scans: {rel_lidar_path}'

    cur_infos = gen_info_sequence(sequence, pose_file, rel_lidar_path, rel_cam_path)
    all_infos.extend(cur_infos)
    return all_infos


if __name__ == '__main__':
    data_root = raw_root("kitti", "/path/to/kitti")
    info_root = os.path.join(preprocessed_root("kitti"), "info")
    os.makedirs(info_root, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "index"), exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "bev"), exist_ok=True)

    if prep_selected("00"):
        sequence = '00'
        all_infos = gen_info(data_root, sequence)
        with open(os.path.join(info_root, 'kitti_infos-00.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("02"):
        sequence = '02'
        all_infos = gen_info(data_root, sequence)
        with open(os.path.join(info_root, 'kitti_infos-02.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("05"):
        sequence = '05'
        all_infos = gen_info(data_root, sequence)
        with open(os.path.join(info_root, 'kitti_infos-05.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

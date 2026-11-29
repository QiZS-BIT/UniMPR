import os
import sys
_here = os.path.abspath(os.path.dirname(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isfile(os.path.join(_root, "config", "paths.py")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, _root)
from config.paths import data_root as preprocessed_root, raw_root

import os
import numpy as np
import csv
import pickle
from dataset.OxfordRadar.utils import find_nearest_ndx
from scipy.interpolate import interp1d


def read_synchronized_data(poses_filepath, data_filepath, t_tolerance, modality):
    system_timestamps = np.zeros((0,), dtype=np.int64)
    poses = np.zeros((0, 2), dtype=np.float64)
    with open(poses_filepath, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)
        for row in reader:
            system_timestamps = np.hstack((system_timestamps, np.array(int(row[0]))))
            poses = np.vstack((poses, np.array([float(row[8]), float(row[9])])))

    sorted_ndx = np.argsort(system_timestamps, axis=0)
    system_timestamps = system_timestamps[sorted_ndx]
    poses = poses[sorted_ndx]

    if modality == 'c':
        yaw_filepath = os.path.join(poses_filepath[:-12], 'radar_odometry.csv')
        yaw_system_timestamps = list()
        with open(yaw_filepath, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.reader(file)
            next(reader)
            row = next(reader)
            yaw_system_timestamps.append(np.int64(row[9]))
        yaws = list()
        yaws.append(0.)
        if '2019-01-15-13-06-37' in str(poses_filepath):
            yaws[0] -= 2.5
        if '2019-01-17-12-48-25' in str(poses_filepath):
            yaws[0] += 1.65
        with open(yaw_filepath, mode='r', newline='', encoding='utf-8') as file:
            reader = csv.reader(file)
            next(reader)
            for row in reader:
                yaw_system_timestamps.append(float(row[8]))
                cur_yaw = yaws[-1] - float(row[7])
                cur_yaw = cur_yaw % (2 * np.pi)
                if cur_yaw > np.pi:
                    cur_yaw -= 2 * np.pi
                elif cur_yaw < -np.pi:
                    cur_yaw += 2 * np.pi
                yaws.append(cur_yaw)
        yaw_system_timestamps = np.array(yaw_system_timestamps)
        yaws = np.array(yaws)
        yaw_sorted_ndx = np.argsort(yaw_system_timestamps, axis=0)
        yaw_system_timestamps = yaw_system_timestamps[yaw_sorted_ndx]
        yaws = yaws[yaw_sorted_ndx]
        yaw_interp = interp1d(yaw_system_timestamps, yaws)

    if modality == 'l':
        all_data_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(data_filepath) if os.path.splitext(f)[1] == '.bin']
        all_data_timestamps.sort()
    elif modality == 'r':
        all_data_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(data_filepath) if os.path.splitext(f)[1] == '.png']
        all_data_timestamps.sort()
    elif modality == 'c':
        all_data_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(data_filepath) if os.path.splitext(f)[1] == '.png']
        all_data_timestamps.sort()
    else:
        raise NotImplementedError

    synchronized_data_list = []
    count_rejected = 0

    for ndx, data_ts in enumerate(all_data_timestamps):
        synchronized_data_dict = dict()

        closest_pose_ts_ndx = find_nearest_ndx(data_ts, system_timestamps)
        system_ts = system_timestamps[closest_pose_ts_ndx]
        delta_p = abs(system_ts - data_ts)
        if delta_p > t_tolerance * 1000000:
            count_rejected += 1
            continue
        if modality == 'c':
            if data_ts < yaw_system_timestamps[0] or data_ts > yaw_system_timestamps[-1]:
                count_rejected += 1
                continue
            data_yaw = yaw_interp(data_ts)

        if modality == 'l':
            synchronized_data_dict['lidar_ts'] = data_ts
        elif modality == 'r':
            synchronized_data_dict['radar_ts'] = data_ts
        elif modality == 'c':
            synchronized_data_dict['cam_ts'] = data_ts
            synchronized_data_dict['yaw'] = data_yaw
        synchronized_data_dict['pose'] = poses[closest_pose_ts_ndx]

        synchronized_data_list.append(synchronized_data_dict)

    print(f'{len(synchronized_data_list)} samples with valid pose, {count_rejected} rejected due to unknown pose')
    return synchronized_data_list


def gen_info_sequence(sequence_name, poses_file, data_filepath, t_tolerance, modality):
    infos = list()
    synchronized_data_list = read_synchronized_data(poses_file, data_filepath, t_tolerance, modality)

    for synchronized_data_dict in synchronized_data_list:
        info = dict()
        info['sequence_name'] = sequence_name

        lidar_infos = dict()
        radar_infos = dict()
        cam_infos = dict()

        if modality == 'l':
            info['timestamp'] = synchronized_data_dict['lidar_ts']
            lidar_names = ['LIDAR_TOP']
            for lidar_name in lidar_names:
                lidar_info = dict()
                lidar_info['ego_pose'] = synchronized_data_dict['pose']
                lidar_info['filename'] = os.path.join(data_filepath, str(synchronized_data_dict['lidar_ts']) + '.bin')
                lidar_infos[lidar_name] = lidar_info
            info['lidar_infos'] = lidar_infos
        elif modality == 'r':
            info['timestamp'] = synchronized_data_dict['radar_ts']
            radar_names = ['RADAR_TOP']
            for radar_name in radar_names:
                radar_info = dict()
                radar_info['ego_pose'] = synchronized_data_dict['pose']
                radar_info['filename'] = os.path.join(data_filepath, str(synchronized_data_dict['radar_ts']) + '.png')
                radar_infos[radar_name] = radar_info
            info['radar_infos'] = radar_infos
        elif modality == 'c':
            info['timestamp'] = synchronized_data_dict['cam_ts']
            cam_names = ['Cam_C']
            for cam_name in cam_names:
                cam_info = dict()
                cam_info['ego_pose'] = synchronized_data_dict['pose']
                cam_info['yaw'] = synchronized_data_dict['yaw']
                cam_info['filename'] = os.path.join(data_filepath, str(synchronized_data_dict['cam_ts']) + '.png')
                cam_infos[cam_name] = cam_info
            info['cam_infos'] = cam_infos
        else:
            raise NotImplementedError

        infos.append(info)

    return infos


def gen_info(dataset_root, sequences, pose_time_tolerance, modality):
    all_infos = list()
    for sequence in sequences:
        sequence_path = os.path.join(dataset_root, sequence)
        assert os.path.exists(sequence_path), f'Cannot access sequence: {sequence_path}'

        pose_file = os.path.join(str(sequence_path), 'gps/gps.csv')
        assert os.path.exists(pose_file), f'Cannot access global pose file: {pose_file}'

        if modality == 'l':
            rel_lidar_path = os.path.join(sequence, 'velodyne_left')
            lidar_path = os.path.join(dataset_root, rel_lidar_path)
            assert os.path.exists(lidar_path), f'Cannot access lidar scans: {lidar_path}'
            data_path = lidar_path
        elif modality == 'r':
            rel_radar_path = os.path.join(sequence, 'radar')
            radar_path = os.path.join(dataset_root, rel_radar_path)
            assert os.path.exists(radar_path), f'Cannot access radar scans: {radar_path}'
            data_path = radar_path
        elif modality == 'c':
            rel_cam_path = os.path.join(sequence, 'stereo_224/centre')
            cam_path = os.path.join(dataset_root, rel_cam_path)
            assert os.path.exists(cam_path), f'Cannot access radar scans: {cam_path}'
            data_path = cam_path
        else:
            raise NotImplementedError

        cur_infos = gen_info_sequence(sequence, pose_file, data_path, pose_time_tolerance, modality)
        all_infos.extend(cur_infos)
    return all_infos


if __name__ == '__main__':
    data_root = raw_root("oxford", "/path/to/oxford")
    info_root = os.path.join(preprocessed_root("oxford"), "info")
    os.makedirs(info_root, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "index"), exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "bev"), exist_ok=True)
    pose_time_tolerance = 1.

    # ------------------------------------------------------------------
    sequences = ['2019-01-11-13-24-51', '2019-01-15-13-06-37']
    all_infos = gen_info(data_root, sequences, pose_time_tolerance, 'l')
    with open(os.path.join(info_root, 'l_oxford_infos-2019-01-11-13-24-51.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)
    all_infos = gen_info(data_root, sequences, pose_time_tolerance, 'r')
    with open(os.path.join(info_root, 'r_oxford_infos-2019-01-11-13-24-51.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)
    all_infos = gen_info(data_root, sequences, pose_time_tolerance, 'c')
    with open(os.path.join(info_root, 'c_oxford_infos-2019-01-11-13-24-51.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)

    # ------------------------------------------------------------------
    sequences = ['2019-01-11-14-37-14', '2019-01-17-12-48-25']
    all_infos = gen_info(data_root, sequences, pose_time_tolerance, 'l')
    with open(os.path.join(info_root, 'l_oxford_infos-2019-01-11-14-37-14.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)
    all_infos = gen_info(data_root, sequences, pose_time_tolerance, 'r')
    with open(os.path.join(info_root, 'r_oxford_infos-2019-01-11-14-37-14.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)
    all_infos = gen_info(data_root, sequences, pose_time_tolerance, 'c')
    with open(os.path.join(info_root, 'c_oxford_infos-2019-01-11-14-37-14.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)

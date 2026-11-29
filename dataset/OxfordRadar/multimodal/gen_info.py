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
import csv
import pickle
from dataset.OxfordRadar.utils import find_nearest_ndx
from scipy.interpolate import interp1d


def read_synchronized_data(poses_filepath, lidar_filepath, cam_filepath, radar_filepath, t_tolerance):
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

    yaw_filepath = os.path.join(poses_filepath[:-12], 'radar_odometry.csv')
    yaw_system_timestamps = list()
    with open(yaw_filepath, mode='r', newline='', encoding='utf-8') as file:
        reader = csv.reader(file)
        next(reader)
        row = next(reader)
        yaw_system_timestamps.append(np.int64(row[9]))
    yaws = list()
    yaws.append(0.)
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

    all_lidar_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(lidar_filepath) if os.path.splitext(f)[1] == '.bin']
    all_lidar_timestamps.sort()
    all_radar_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(radar_filepath) if os.path.splitext(f)[1] == '.png']
    all_radar_timestamps.sort()
    all_cam_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(cam_filepath) if os.path.splitext(f)[1] == '.png']
    all_cam_timestamps.sort()

    synchronized_data_list = []
    count_rejected = 0

    for ndx, lidar_ts in enumerate(all_lidar_timestamps):
        synchronized_data_dict = dict()

        closest_pose_ts_ndx = find_nearest_ndx(lidar_ts, system_timestamps)
        system_ts = system_timestamps[closest_pose_ts_ndx]
        closest_cam_ts_ndx = find_nearest_ndx(lidar_ts, all_cam_timestamps)
        cam_ts = all_cam_timestamps[closest_cam_ts_ndx]
        closest_radar_ts_ndx = find_nearest_ndx(lidar_ts, all_radar_timestamps)
        radar_ts = all_radar_timestamps[closest_radar_ts_ndx]
        delta_p = abs(system_ts - lidar_ts)
        delta_c = abs(cam_ts - lidar_ts)
        delta_r = abs(radar_ts - lidar_ts)
        if (delta_p > t_tolerance * 1000000) or (delta_c > t_tolerance * 50000) or (delta_r > t_tolerance * 50000):
            count_rejected += 1
            continue
        if lidar_ts < yaw_system_timestamps[0] or lidar_ts > yaw_system_timestamps[-1]:
            count_rejected += 1
            continue
        data_yaw = yaw_interp(lidar_ts)

        synchronized_data_dict['lidar_ts'] = lidar_ts
        synchronized_data_dict['radar_ts'] = radar_ts
        synchronized_data_dict['cam_ts'] = cam_ts
        synchronized_data_dict['yaw'] = data_yaw
        synchronized_data_dict['pose'] = poses[closest_pose_ts_ndx]

        synchronized_data_list.append(synchronized_data_dict)

    print(f'{len(synchronized_data_list)} samples with valid pose, {count_rejected} rejected due to unknown pose')
    return synchronized_data_list


def gen_info_sequence(sequence_name, poses_file, lidar_filepath, cam_filepath, radar_filepath, t_tolerance):
    infos = list()
    synchronized_data_list = read_synchronized_data(poses_file, lidar_filepath, cam_filepath, radar_filepath, t_tolerance)

    for synchronized_data_dict in synchronized_data_list:
        info = dict()
        info['sequence_name'] = sequence_name
        info['timestamp'] = synchronized_data_dict['lidar_ts']
        lidar_names = ['LIDAR_TOP']
        cam_names = ['Cam_C']
        radar_names = ['RADAR_TOP']
        lidar_infos = dict()
        cam_infos = dict()
        radar_infos = dict()

        for radar_name in radar_names:
            radar_info = dict()
            radar_info['ego_pose'] = synchronized_data_dict['pose']
            radar_info['filename'] = os.path.join(radar_filepath, str(synchronized_data_dict['radar_ts']) + '.png')
            radar_infos[radar_name] = radar_info

        for cam_name in cam_names:
            cam_info = dict()
            cam_info['ego_pose'] = synchronized_data_dict['pose']
            cam_info['yaw'] = synchronized_data_dict['yaw']
            cam_info['filename'] = os.path.join(cam_filepath, str(synchronized_data_dict['cam_ts']) + '.png')
            cam_infos[cam_name] = cam_info

        for lidar_name in lidar_names:
            lidar_info = dict()
            lidar_info['ego_pose'] = synchronized_data_dict['pose']
            lidar_info['filename'] = os.path.join(lidar_filepath, str(synchronized_data_dict['lidar_ts']) + '.bin')
            lidar_infos[lidar_name] = lidar_info

        info['cam_infos'] = cam_infos
        info['radar_infos'] = radar_infos
        info['lidar_infos'] = lidar_infos
        infos.append(info)

    return infos


def gen_info(dataset_root, sequences, pose_time_tolerance):
    all_infos = list()
    for sequence in sequences:
        sequence_path = os.path.join(dataset_root, sequence)
        assert os.path.exists(sequence_path), f'Cannot access sequence: {sequence_path}'

        pose_file = os.path.join(str(sequence_path), 'gps/gps.csv')
        assert os.path.exists(pose_file), f'Cannot access global pose file: {pose_file}'

        rel_lidar_path = os.path.join(sequence, 'velodyne_left')
        lidar_path = os.path.join(dataset_root, rel_lidar_path)
        assert os.path.exists(lidar_path), f'Cannot access lidar scans: {lidar_path}'

        rel_radar_path = os.path.join(sequence, 'radar')
        radar_path = os.path.join(dataset_root, rel_radar_path)
        assert os.path.exists(radar_path), f'Cannot access radar scans: {radar_path}'

        rel_cam_path = os.path.join(sequence, 'stereo_224/centre')
        cam_path = os.path.join(dataset_root, rel_cam_path)
        assert os.path.exists(cam_path), f'Cannot access radar scans: {cam_path}'

        cur_infos = gen_info_sequence(sequence, pose_file, lidar_path, cam_path, radar_path, pose_time_tolerance)
        all_infos.extend(cur_infos)
    return all_infos


if __name__ == '__main__':
    data_root = raw_root("oxford", "/path/to/oxford")
    info_root = os.path.join(preprocessed_root("oxford"), "info")
    os.makedirs(info_root, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "index"), exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "bev"), exist_ok=True)
    pose_time_tolerance = 1.

    if prep_selected("2019-01-11-13-24-51"):
        sequences = ['2019-01-11-13-24-51', '2019-01-15-13-06-37']
        all_infos = gen_info(data_root, sequences, pose_time_tolerance)
        with open(os.path.join(info_root, 'oxford_infos-2019-01-11-13-24-51.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2019-01-11-14-37-14"):
        sequences = ['2019-01-11-14-37-14', '2019-01-17-12-48-25']
        all_infos = gen_info(data_root, sequences, pose_time_tolerance)
        with open(os.path.join(info_root, 'oxford_infos-2019-01-11-14-37-14.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2019-01-18-14-46-59"):
        sequences = ['2019-01-10-14-50-05', '2019-01-18-14-46-59']
        all_infos = gen_info(data_root, sequences, pose_time_tolerance)
        with open(os.path.join(info_root, 'oxford_infos-2019-01-18-14-46-59.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2019-01-16-14-15-33"):
        sequences = ['2019-01-10-14-50-05', '2019-01-16-14-15-33']
        all_infos = gen_info(data_root, sequences, pose_time_tolerance)
        with open(os.path.join(info_root, 'oxford_infos-2019-01-16-14-15-33.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

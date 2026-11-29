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
import scipy.interpolate


def read_synchronized_data(poses_filepath, cam_filepath, lidar_filepath):
    poses_all = np.loadtxt(poses_filepath, delimiter=",")
    poses_interp = scipy.interpolate.interp1d(poses_all[1:, 0], poses_all[1:, 1:4], kind='linear', axis=0)

    all_lidar_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(lidar_filepath) if os.path.splitext(f)[1] == '.bin']
    all_lidar_timestamps.sort()

    cam_filepath_cam1 = os.path.join(cam_filepath, 'Cam1')
    all_cam_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(cam_filepath_cam1) if os.path.splitext(f)[1] == '.tiff']
    all_cam_timestamps.sort()

    synchronized_data_list = []
    count_rejected = 0

    for ndx, lidar_ts in enumerate(all_lidar_timestamps):
        if lidar_ts < poses_all[1, 0] or lidar_ts > poses_all[-1, 0]:
            count_rejected += 1
            continue

        synchronized_data_dict = dict()
        if lidar_ts not in all_cam_timestamps:
            count_rejected += 1
            continue
        cur_pose = poses_interp(lidar_ts)

        synchronized_data_dict['cam_ts'] = lidar_ts
        synchronized_data_dict['lidar_ts'] = lidar_ts
        synchronized_data_dict['pose'] = np.array([cur_pose[1], cur_pose[0], -cur_pose[2]])

        synchronized_data_list.append(synchronized_data_dict)

    print(f'{len(synchronized_data_list)} samples with valid pose, {count_rejected} rejected due to unknown pose')
    return synchronized_data_list


def gen_info_sequence(sequence_name, poses_file, cam_filepath, lidar_filepath):
    infos = list()
    synchronized_data_list = read_synchronized_data(poses_file, cam_filepath, lidar_filepath)

    for synchronized_data_dict in synchronized_data_list:
        info = dict()
        info['sequence_name'] = sequence_name
        info['timestamp'] = synchronized_data_dict['lidar_ts']
        cam_names = ['Cam1', 'Cam2', 'Cam3', 'Cam4', 'Cam5']
        lidar_names = ['LIDAR_TOP']
        cam_infos = dict()
        lidar_infos = dict()

        for cam_name in cam_names:
            cam_info = dict()
            cam_info['ego_pose'] = synchronized_data_dict['pose']
            cam_info['filename'] = os.path.join(cam_filepath, cam_name, str(synchronized_data_dict['cam_ts']) + '.tiff')
            cam_infos[cam_name] = cam_info

        for lidar_name in lidar_names:
            lidar_info = dict()
            lidar_info['ego_pose'] = synchronized_data_dict['pose']
            lidar_info['filename'] = os.path.join(lidar_filepath, str(synchronized_data_dict['lidar_ts']) + '.bin')
            lidar_infos[lidar_name] = lidar_info

        info['cam_infos'] = cam_infos
        info['lidar_infos'] = lidar_infos
        infos.append(info)

    return infos


def gen_info(dataset_root, sequences):
    all_infos = list()
    for sequence in sequences:
        sequence_path = os.path.join(dataset_root, sequence)
        assert os.path.exists(sequence_path), f'Cannot access sequence: {sequence_path}'

        pose_file = os.path.join(str(sequence_path), 'groundtruth_' + sequence + '.csv')
        assert os.path.exists(pose_file), f'Cannot access global pose file: {pose_file}'

        rel_cam_path = os.path.join(sequence, 'lb3_224')
        cam_path = os.path.join(dataset_root, rel_cam_path)
        assert os.path.exists(cam_path), f'Cannot access images: {cam_path}'

        rel_lidar_path = os.path.join(sequence, 'velodyne_sync')
        lidar_path = os.path.join(dataset_root, rel_lidar_path)
        assert os.path.exists(lidar_path), f'Cannot access lidar scans: {lidar_path}'

        cur_infos = gen_info_sequence(sequence, pose_file, cam_path, lidar_path)
        all_infos.extend(cur_infos)
    return all_infos


if __name__ == '__main__':
    data_root = raw_root("nclt", "/path/to/nclt")
    info_root = os.path.join(preprocessed_root("nclt"), "info")
    os.makedirs(info_root, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "index"), exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "bev"), exist_ok=True)

    if prep_selected("2012-02-04"):
        sequences = ['2012-02-04', '2012-03-17']
        all_infos = gen_info(data_root, sequences)
        with open(os.path.join(info_root, 'nclt_infos-2012-02-04.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2012-01-08"):
        sequences = ['2012-01-08', '2012-05-26']
        all_infos = gen_info(data_root, sequences)
        with open(os.path.join(info_root, 'nclt_infos-2012-01-08.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2012-06-15"):
        sequences = ['2012-01-08', '2012-06-15']
        all_infos = gen_info(data_root, sequences)
        with open(os.path.join(info_root, 'nclt_infos-2012-06-15.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2012-09-28"):
        sequences = ['2012-01-08', '2012-09-28']
        all_infos = gen_info(data_root, sequences)
        with open(os.path.join(info_root, 'nclt_infos-2012-09-28.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2013-02-23"):
        sequences = ['2012-01-08', '2013-02-23']
        all_infos = gen_info(data_root, sequences)
        with open(os.path.join(info_root, 'nclt_infos-2013-02-23.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

    if prep_selected("2013-04-05"):
        sequences = ['2012-01-08', '2013-04-05']
        all_infos = gen_info(data_root, sequences)
        with open(os.path.join(info_root, 'nclt_infos-2013-04-05.pkl'), 'wb') as f:
            pickle.dump(all_infos, f)

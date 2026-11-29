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
import pickle
import scipy.interpolate


def read_synchronized_data(poses_filepath, data_filepath, modality):
    poses_all = np.loadtxt(poses_filepath, delimiter=",")
    poses_interp = scipy.interpolate.interp1d(poses_all[1:, 0], poses_all[1:, 1:4], kind='linear', axis=0)

    if modality == 'l':
        all_data_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(data_filepath) if os.path.splitext(f)[1] == '.bin']
        all_data_timestamps.sort()
    elif modality == 'c':
        cam_filepath_cam1 = os.path.join(data_filepath, 'Cam1')
        all_data_timestamps = [int(os.path.splitext(f)[0]) for f in os.listdir(cam_filepath_cam1) if os.path.splitext(f)[1] == '.tiff']
        all_data_timestamps.sort()
    else:
        raise NotImplementedError

    synchronized_data_list = []
    count_rejected = 0

    for ndx, data_ts in enumerate(all_data_timestamps):
        if data_ts < poses_all[1, 0] or data_ts > poses_all[-1, 0]:
            count_rejected += 1
            continue

        synchronized_data_dict = dict()
        cur_pose = poses_interp(data_ts)

        if modality == 'l':
            synchronized_data_dict['lidar_ts'] = data_ts
        elif modality == 'c':
            synchronized_data_dict['cam_ts'] = data_ts
        synchronized_data_dict['pose'] = np.array([cur_pose[1], cur_pose[0], -cur_pose[2]])

        synchronized_data_list.append(synchronized_data_dict)

    print(f'{len(synchronized_data_list)} samples with valid pose, {count_rejected} rejected due to unknown pose')
    return synchronized_data_list


def gen_info_sequence(sequence_name, poses_file, data_filepath, modality):
    infos = list()
    synchronized_data_list = read_synchronized_data(poses_file, data_filepath, modality)

    for synchronized_data_dict in synchronized_data_list:
        info = dict()
        info['sequence_name'] = sequence_name

        if modality == 'l':
            info['timestamp'] = synchronized_data_dict['lidar_ts']
            lidar_names = ['LIDAR_TOP']
            lidar_infos = dict()
            for lidar_name in lidar_names:
                lidar_info = dict()
                lidar_info['ego_pose'] = synchronized_data_dict['pose']
                lidar_info['filename'] = os.path.join(data_filepath, str(synchronized_data_dict['lidar_ts']) + '.bin')
                lidar_infos[lidar_name] = lidar_info
            info['lidar_infos'] = lidar_infos
        elif modality == 'c':
            info['timestamp'] = synchronized_data_dict['cam_ts']
            cam_names = ['Cam1', 'Cam2', 'Cam3', 'Cam4', 'Cam5']
            cam_infos = dict()
            for cam_name in cam_names:
                cam_info = dict()
                cam_info['ego_pose'] = synchronized_data_dict['pose']
                cam_info['filename'] = os.path.join(data_filepath, cam_name, str(synchronized_data_dict['cam_ts']) + '.tiff')
                cam_infos[cam_name] = cam_info
            info['cam_infos'] = cam_infos
        else:
            raise NotImplementedError

        infos.append(info)

    return infos


def gen_info(dataset_root, sequences, modality):
    all_infos = list()
    for sequence in sequences:
        sequence_path = os.path.join(dataset_root, sequence)
        assert os.path.exists(sequence_path), f'Cannot access sequence: {sequence_path}'

        pose_file = os.path.join(str(sequence_path), 'groundtruth_' + sequence + '.csv')
        assert os.path.exists(pose_file), f'Cannot access global pose file: {pose_file}'

        if modality == 'l':
            rel_lidar_path = os.path.join(sequence, 'velodyne_sync')
            lidar_path = os.path.join(dataset_root, rel_lidar_path)
            assert os.path.exists(lidar_path), f'Cannot access lidar scans: {lidar_path}'
            data_path = lidar_path
        elif modality == 'c':
            rel_cam_path = os.path.join(sequence, 'lb3_224')
            cam_path = os.path.join(dataset_root, rel_cam_path)
            assert os.path.exists(cam_path), f'Cannot access images: {cam_path}'
            data_path = cam_path
        else:
            raise NotImplementedError

        cur_infos = gen_info_sequence(sequence, pose_file, data_path, modality)
        all_infos.extend(cur_infos)
    return all_infos


if __name__ == '__main__':
    data_root = raw_root("nclt", "/path/to/nclt")
    info_root = os.path.join(preprocessed_root("nclt"), "info")
    os.makedirs(info_root, exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "index"), exist_ok=True)
    os.makedirs(os.path.join(os.path.dirname(info_root), "bev"), exist_ok=True)

    # --------------------------------------------------------
    sequences = ['2012-02-04', '2012-03-17']
    all_infos = gen_info(data_root, sequences, 'l')
    with open(os.path.join(info_root, 'l_nclt_infos-2012-02-04.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)
    all_infos = gen_info(data_root, sequences, 'c')
    with open(os.path.join(info_root, 'c_nclt_infos-2012-02-04.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)

    # --------------------------------------------------------
    sequences = ['2012-01-08', '2012-05-26']
    all_infos = gen_info(data_root, sequences, 'l')
    with open(os.path.join(info_root, 'l_nclt_infos-2012-01-08.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)
    all_infos = gen_info(data_root, sequences, 'c')
    with open(os.path.join(info_root, 'c_nclt_infos-2012-01-08.pkl'), 'wb') as f:
        pickle.dump(all_infos, f)

import os
import sys
_here = os.path.abspath(os.path.dirname(__file__))
_root = _here
while _root != os.path.dirname(_root) and not os.path.isfile(os.path.join(_root, "config", "paths.py")):
    _root = os.path.dirname(_root)
if _root not in sys.path:
    sys.path.insert(0, _root)
from config.paths import data_root as preprocessed_root, prep_selected, raw_root

import numpy as np
from sklearn.neighbors import NearestNeighbors
import os
import random
import pickle


def process_infos(infos_filepath):
    with open(infos_filepath, 'rb') as f:
        infos = pickle.load(f)

    pos_whole = []
    for i, info in enumerate(infos):
        pos = info['lidar_infos']['LIDAR_TOP']['ego_pose']
        pos_whole.append(np.array([pos[0, 3], pos[2, 3]]))

    pos_whole = np.array(pos_whole, dtype=np.float32)
    pos_whole = np.concatenate(
        (np.arange(len(pos_whole), dtype=np.int32).reshape(-1, 1), np.array(pos_whole)),
        axis=1).astype(np.float32)
    print(pos_whole.shape)

    return pos_whole


if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    dataroot = preprocessed_root("kitti")
    os.makedirs(os.path.join(dataroot, "index"), exist_ok=True)

    if prep_selected("00"):
        infos_path = os.path.join(dataroot, 'info', 'kitti_infos-00.pkl')
        pos_whole = process_infos(infos_path)
        np.save(os.path.join(dataroot, 'index', 'kitti_infos-00_whole.npy'), pos_whole)

    if prep_selected("02"):
        infos_path = os.path.join(dataroot, 'info', 'kitti_infos-02.pkl')
        pos_whole = process_infos(infos_path)
        np.save(os.path.join(dataroot, 'index', 'kitti_infos-02_whole.npy'), pos_whole)

    if prep_selected("05"):
        infos_path = os.path.join(dataroot, 'info', 'kitti_infos-05.pkl')
        pos_whole = process_infos(infos_path)
        np.save(os.path.join(dataroot, 'index', 'kitti_infos-05_whole.npy'), pos_whole)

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
from dataset.MulRan.utils import in_train_split, in_test_split
from tqdm import tqdm


def process_infos(infos_filepath, test_seq_name, dis_th_db=1.0, pos_th=5.0):
    with open(infos_filepath, 'rb') as f:
        infos = pickle.load(f)

    pos_whole = []
    sequence_names = []

    for i, info in enumerate(infos):
        pos = info['lidar_infos']['LIDAR_TOP']['ego_pose']
        pos_whole.append(np.array([pos[0], pos[1]]))
        sequence_name = info['sequence_name']
        sequence_names.append(int(sequence_name.replace("-", "")))

    pos_whole = np.array(pos_whole, dtype=np.float32)
    sequence_names = np.array(sequence_names, dtype=np.int32).reshape(-1, 1)
    print('total frames: ', pos_whole.shape[0])

    fi_db_train, _ = np.where(sequence_names != int(test_seq_name.replace("-", "")))
    fi_val_test, _ = np.where(sequence_names == int(test_seq_name.replace("-", "")))

    pos_whole = np.concatenate(
        (np.arange(len(pos_whole), dtype=np.int32).reshape(-1, 1), np.array(pos_whole)),
        axis=1).astype(np.float32)
    pos_db_train = pos_whole[fi_db_train]
    pos_db = pos_db_train[0, :].reshape(1, -1)
    for i in range(1, pos_db_train.shape[0]):
        knn = NearestNeighbors(n_neighbors=1)
        knn.fit(pos_db[:, 1:3])
        dis, index = knn.kneighbors(pos_db_train[i, 1:3].reshape(1, -1), 1, return_distance=True)
        if dis > dis_th_db:
            pos_db = np.concatenate((pos_db, pos_db_train[i, :].reshape(1, -1)), axis=0)
    print("database frames: ", pos_db.shape[0])

    pos_val_test = pos_whole[fi_val_test]
    pos_val_test_dsp = pos_val_test[0, :].reshape(1, -1)
    for i in range(1, pos_val_test.shape[0]):
        knn = NearestNeighbors(n_neighbors=1)
        knn.fit(pos_val_test_dsp[:, 1:3])
        dis, index = knn.kneighbors(pos_val_test[i, 1:3].reshape(1, -1), 1, return_distance=True)
        if dis > dis_th_db:
            pos_val_test_dsp = np.concatenate((pos_val_test_dsp, pos_val_test[i, :].reshape(1, -1)), axis=0)
    pos_val_test = pos_val_test_dsp

    knn = NearestNeighbors(n_neighbors=1)
    knn.fit(pos_db[:, 1:3])
    pos_val_test_new = list()
    for i in range(len(pos_val_test)):
        dis, index = knn.kneighbors(pos_val_test[i, 1:3].reshape(1, -1), 1, return_distance=True)
        if dis < pos_th:
            pos_val_test_new.append(pos_val_test[i, :])
    pos_val_test = np.array(pos_val_test_new)
    print("train query frames: ", pos_val_test.shape[0])

    return pos_whole, pos_db, pos_val_test


if __name__ == '__main__':
    random.seed(0)
    np.random.seed(0)
    dataroot = preprocessed_root("nclt")
    os.makedirs(os.path.join(dataroot, "index"), exist_ok=True)

    if prep_selected("2012-02-04"):
        infos_path = os.path.join(dataroot, 'info', 'nclt_infos-2012-02-04.pkl')
        test_sequence_name = '2012-03-17'
        pos_whole, pos_db, pos_train_query = process_infos(infos_path, test_sequence_name, 0.3, 9.0)
        np.save(os.path.join(dataroot, 'index', '2012-02-04_whole.npy'), pos_whole)
        np.save(os.path.join(dataroot, 'index', '2012-02-04_db.npy'), np.concatenate([pos_db], axis=0))
        np.save(os.path.join(dataroot, 'index', '2012-02-04_train_query.npy'), np.concatenate([pos_train_query], axis=0))

    if prep_selected("2012-01-08"):
        infos_path = os.path.join(dataroot, 'info', 'nclt_infos-2012-01-08.pkl')
        test_sequence_name = '2012-05-26'
        pos_whole, pos_db, pos_train_query = process_infos(infos_path, test_sequence_name, 0.3, 9.0)
        np.save(os.path.join(dataroot, 'index', '2012-01-08_whole.npy'), pos_whole)
        np.save(os.path.join(dataroot, 'index', '2012-01-08_db.npy'), np.concatenate([pos_db], axis=0))
        np.save(os.path.join(dataroot, 'index', '2012-01-08_train_query.npy'), np.concatenate([pos_train_query], axis=0))

    if prep_selected("2012-06-15"):
        infos_path = os.path.join(dataroot, 'info', 'nclt_infos-2012-06-15.pkl')
        test_sequence_name = '2012-06-15'
        pos_whole, pos_db, pos_train_query = process_infos(infos_path, test_sequence_name, 0.3, 9.0)
        np.save(os.path.join(dataroot, 'index', '2012-06-15_whole.npy'), pos_whole)
        np.save(os.path.join(dataroot, 'index', '2012-06-15_db.npy'), np.concatenate([pos_db], axis=0))
        np.save(os.path.join(dataroot, 'index', '2012-06-15_test_query.npy'), np.concatenate([pos_train_query], axis=0))

    if prep_selected("2012-09-28"):
        infos_path = os.path.join(dataroot, 'info', 'nclt_infos-2012-09-28.pkl')
        test_sequence_name = '2012-09-28'
        pos_whole, pos_db, pos_train_query = process_infos(infos_path, test_sequence_name, 0.3, 9.0)
        np.save(os.path.join(dataroot, 'index', '2012-09-28_whole.npy'), pos_whole)
        np.save(os.path.join(dataroot, 'index', '2012-09-28_db.npy'), np.concatenate([pos_db], axis=0))
        np.save(os.path.join(dataroot, 'index', '2012-09-28_test_query.npy'), np.concatenate([pos_train_query], axis=0))

    if prep_selected("2013-02-23"):
        infos_path = os.path.join(dataroot, 'info', 'nclt_infos-2013-02-23.pkl')
        test_sequence_name = '2013-02-23'
        pos_whole, pos_db, pos_train_query = process_infos(infos_path, test_sequence_name, 0.3, 9.0)
        np.save(os.path.join(dataroot, 'index', '2013-02-23_whole.npy'), pos_whole)
        np.save(os.path.join(dataroot, 'index', '2013-02-23_db.npy'), np.concatenate([pos_db], axis=0))
        np.save(os.path.join(dataroot, 'index', '2013-02-23_test_query.npy'), np.concatenate([pos_train_query], axis=0))

    if prep_selected("2013-04-05"):
        infos_path = os.path.join(dataroot, 'info', 'nclt_infos-2013-04-05.pkl')
        test_sequence_name = '2013-04-05'
        pos_whole, pos_db, pos_train_query = process_infos(infos_path, test_sequence_name, 0.3, 9.0)
        np.save(os.path.join(dataroot, 'index', '2013-04-05_whole.npy'), pos_whole)
        np.save(os.path.join(dataroot, 'index', '2013-04-05_db.npy'), np.concatenate([pos_db], axis=0))
        np.save(os.path.join(dataroot, 'index', '2013-04-05_test_query.npy'), np.concatenate([pos_train_query], axis=0))

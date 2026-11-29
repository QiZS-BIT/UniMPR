import os
import pickle
import numpy as np
import cv2
import math
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors
from PIL import Image
from dataset.NCLT.utils import polar_to_cartesian, cartesian_to_polar, ssc_to_homo
import torch.nn.functional as F
import random
from torchvision.transforms import transforms, autoaugment
from nuscenes.nuscenes import transform_matrix, Quaternion
from scipy.spatial.transform import Rotation


class BaseDataset(Dataset):
    def __init__(self, info_root, bev_dataset_root, w=900, h=200, measure_range=80.0, trans_threshold=None):
        super(BaseDataset, self).__init__()
        self.info_root = info_root
        self.bev_dataset_root = bev_dataset_root
        self.lidar_bev_root = os.path.join(self.bev_dataset_root, 'lidar')

        self.cam_channels = ['Cam1', 'Cam2', 'Cam3', 'Cam4', 'Cam5']
        resize = [224, 224]
        self.img_transforms = transforms.Compose([
            # transforms.Resize(resize, interpolation=transforms.InterpolationMode.BILINEAR),
            # autoaugment.RandAugment(num_ops=3, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

        self.infos = self.read_info()
        self.l_bev_w = w
        self.l_bev_h = h
        self.trans_threshold = trans_threshold
        self.measure_range = measure_range

    def __getitem__(self, item):
        pass

    def __len__(self):
        pass

    def read_info(self):
        infos = list()
        for cur_info_root in self.info_root:
            with open(cur_info_root, 'rb') as f:
                infos.extend(pickle.load(f))
        return infos

    def load_data(self, index, l_enable=True, c_enable=True):
        if c_enable:
            imgs = self.load_imgs(index)
            imgs = imgs.to(dtype=torch.float32)
            intr, c_l = self.load_img_metas(index)
            lidar_points = self.load_lidar(index)
            lidar_points = lidar_points.to(dtype=torch.float32)
        else:
            imgs = None
            intr = None
            c_l = None
            lidar_points = None

        if l_enable:
            l_bev = self.load_bev(index)
            l_bev = l_bev.to(dtype=torch.float32)
        else:
            l_bev = None
        return imgs, intr, c_l, lidar_points, l_bev

    def load_imgs(self, index):
        imgs = []
        for channel in self.cam_channels:
            cam_data = self.infos[index]['cam_infos'][channel]
            img_path = cam_data['filename']
            if '2012-01-08' in img_path or '2012-06-15' in img_path:
                img_path = img_path.replace('lb3_224', 'lb3_322')
            if '2013-02-23' in img_path:
                img_path = img_path.replace('lb3_224', 'lb3_336')
            if not os.path.exists(img_path):
                raise Exception(f'FileNotFound! {img_path}')
            img = Image.open(img_path)
            img_tensor = self.img_transforms(img)
            imgs.append(img_tensor)
        imgs = torch.stack(imgs)
        return imgs

    def load_lidar(self, index):
        num_angles = 64
        num_radii = 8
        num_heights = 4
        theta = torch.linspace(0, 2 * np.pi, steps=num_angles, dtype=torch.float32)
        r = torch.linspace(10.0, 80.0, steps=num_radii, dtype=torch.float32)
        z = torch.linspace(-16.0, 16.0, steps=num_heights, dtype=torch.float32)
        theta_grid, r_grid, z_grid = torch.meshgrid(theta, r, z, indexing='ij')
        x_coords = r_grid * torch.cos(theta_grid)
        y_coords = r_grid * torch.sin(theta_grid)
        z_coords = z_grid
        point_cloud_stacked = torch.stack([x_coords, y_coords, z_coords], dim=-1)
        point_cloud = point_cloud_stacked.reshape(-1, 3)
        return point_cloud

    # def load_lidar(self, index):
    #     lidar_data = self.infos[index]['lidar_infos']['LIDAR_TOP']
    #     f_name = os.path.basename(lidar_data['filename']).split('.')[0] + '.npy'
    #     f_path = os.path.join(self.downsampled_lidar_root, f_name)
    #     pc = np.load(f_path, allow_pickle=True)
    #     pc = torch.from_numpy(pc)
    #     return pc

    # def load_lidar(self, index):
    #     lidar_filepath = self.infos[index]['lidar_infos']['LIDAR_TOP']['filename']
    #     from dataset.NCLT.utils import load_pc
    #     pc = load_pc(lidar_filepath)[:1000000, :]
    #     pc = torch.from_numpy(pc)
    #     return pc

    def load_bev(self, index):
        cur_info = self.infos[index]
        l_filename = os.path.basename(cur_info['lidar_infos']['LIDAR_TOP']['filename']).split('.')[0] + '.png'
        l_bev_filepath = os.path.join(self.lidar_bev_root, l_filename)

        l_bev = cv2.imread(l_bev_filepath, 0)
        if l_bev is None:
            print(l_bev_filepath)
        l_bev = (l_bev.astype(np.float32)) / 256
        l_bev = l_bev[np.newaxis, :, :].repeat(3, 0)
        l_bev = torch.from_numpy(l_bev)

        return l_bev

    def load_img_metas(self, index):
        # extrinsics = list()
        intrinsics = list()
        C_L = list()
        for channel in self.cam_channels:
            if channel == 'Cam1':
                cam_intr = torch.from_numpy(np.array([[409.719024, 0, 624.237344], [0, 409.719024, 813.94784], [0, 0, 1]])).to(dtype=torch.float32)
            elif channel == 'Cam2':
                cam_intr = torch.from_numpy(np.array([[408.385824, 0, 623.058320], [0, 408.385824, 793.95953], [0, 0, 1]])).to(dtype=torch.float32)
            elif channel == 'Cam3':
                cam_intr = torch.from_numpy(np.array([[406.802144, 0, 617.352928], [0, 406.802144, 810.87420], [0, 0, 1]])).to(dtype=torch.float32)
            elif channel == 'Cam4':
                cam_intr = torch.from_numpy(np.array([[403.920816, 0, 601.929520], [0, 403.920816, 823.27054], [0, 0, 1]])).to(dtype=torch.float32)
            elif channel == 'Cam5':
                cam_intr = torch.from_numpy(np.array([[399.433184, 0, 621.668624], [0, 399.433184, 826.36195], [0, 0, 1]])).to(dtype=torch.float32)
            else:
                cam_intr = None
            intrinsics.append(cam_intr)

            T_body_lb3 = ssc_to_homo([0.035, 0.002, -1.23, -179.93, -0.23, 0.50])
            T_lb3_body = np.linalg.inv(T_body_lb3)
            if channel == 'Cam1':
                T_lb3_c = ssc_to_homo([0.014543, 0.039337, 0.00039, -138.449751, 89.703877, -66.51805])
                T_c_lb3 = np.linalg.inv(T_lb3_c)
                C2L = np.dot(T_c_lb3, T_lb3_body)
            elif channel == 'Cam2':
                T_lb3_c = ssc_to_homo([-0.032674, 0.025928, 0.000176, 160.101024, 89.836345, -56.10116])
                T_c_lb3 = np.linalg.inv(T_lb3_c)
                C2L = np.dot(T_c_lb3, T_lb3_body)
            elif channel == 'Cam3':
                T_lb3_c = ssc_to_homo([-0.034969, -0.022993, 0.00003, 95.603967, 89.724274, -48.64033])
                T_c_lb3 = np.linalg.inv(T_lb3_c)
                C2L = np.dot(T_c_lb3, T_lb3_body)
            elif channel == 'Cam4':
                T_lb3_c = ssc_to_homo([0.011238, -0.040367, -0.00039, -160.239278, 89.812338, 127.47291])
                T_c_lb3 = np.linalg.inv(T_lb3_c)
                C2L = np.dot(T_c_lb3, T_lb3_body)
            elif channel == 'Cam5':
                T_lb3_c = ssc_to_homo([0.041862, -0.001905, -0.00021, 160.868615, 89.914152, 160.61989])
                T_c_lb3 = np.linalg.inv(T_lb3_c)
                C2L = np.dot(T_c_lb3, T_lb3_body)
            else:
                C2L = None
            C2L = torch.from_numpy(C2L).to(dtype=torch.float32)
            C2L[:, 2] = -C2L[:, 2]
            C_L.append(C2L)
        return intrinsics, C_L

    def translate_polar_bev(self, l_bev):
        assert self.trans_threshold is not None
        trans_x = np.random.uniform(self.trans_threshold[0], self.trans_threshold[1])
        trans_y = np.random.uniform(self.trans_threshold[0], self.trans_threshold[1])
        t = np.array([trans_x, trans_y])

        l_bev_np_new = np.zeros_like(l_bev[0, :, :])
        l_bev_np = l_bev[0, :, :].numpy()
        valid_points = np.argwhere(l_bev_np > 0)
        for point in valid_points:
            h_ind, w_ind = point
            r = self.measure_range * h_ind / self.l_bev_h
            yaw = np.pi * (2 * w_ind / self.l_bev_w - 1.0)
            x_cart, y_cart = polar_to_cartesian(r, yaw)
            x_cart_tran, y_cart_tran = np.array([x_cart, y_cart]) + t
            r_tran, yaw_tran = cartesian_to_polar(x_cart_tran, y_cart_tran)
            w_ind_tran = np.floor((0.5 * (yaw_tran / np.pi + 1.0)) * self.l_bev_w).astype(int)
            h_ind_tran = np.floor(r_tran / self.measure_range * self.l_bev_h).astype(int)
            if w_ind_tran < 0 or w_ind_tran >= self.l_bev_w or h_ind_tran < 0 or h_ind_tran >= self.l_bev_h:
                continue
            l_bev_np_new[h_ind_tran, w_ind_tran] = l_bev_np[h_ind, w_ind]
        l_bev_new = l_bev_np_new[np.newaxis, :, :].repeat(3, 0)
        l_bev_new = torch.from_numpy(l_bev_new)
        return l_bev_new

    def rotate_polar_bev(self, l_bev, l_enable):
        random_rot_angle = np.random.random()
        if l_enable:
            l_bev_new = torch.zeros_like(l_bev)
            l_bev_trans = np.floor(random_rot_angle * self.l_bev_w).astype(int)
            l_bev_new[:, :, :l_bev_trans] = l_bev[:, :, :l_bev_trans]
            l_bev[:, :, 0:(self.l_bev_w - l_bev_trans)] = l_bev[:, :, l_bev_trans:]
            l_bev[:, :, (self.l_bev_w - l_bev_trans):] = l_bev_new[:, :, :l_bev_trans]
        return l_bev, random_rot_angle

    def rotate_cartesian_bev(self, l_bev, l_enable):
        l_bev = l_bev.unsqueeze(0)
        random_rot_angle = torch.tensor(np.random.random())
        aff = torch.zeros(1, 2, 3)
        aff[:, 0, 0] = torch.cos(-random_rot_angle)
        aff[:, 0, 1] = torch.sin(-random_rot_angle)
        aff[:, 1, 0] = -torch.sin(-random_rot_angle)
        aff[:, 1, 1] = torch.cos(-random_rot_angle)
        grid = F.affine_grid(aff, torch.Size(l_bev.size()), align_corners=True).type(l_bev.type())
        warped_im = F.grid_sample(l_bev, grid, align_corners=True, mode='nearest')
        l_bev = torch.clamp(warped_im, 0.0, 1.0)
        l_bev = l_bev.squeeze(0)
        return l_bev, random_rot_angle


class TripletDataset(BaseDataset):
    def __init__(self, info_root, bev_dataset_root, database_root_list, query_root_list,
                 n_pos, n_neg, neg_dist_thres, pos_dist_thres, desc_dim, augmentation=True,
                 l_enable=True, c_enable=True):
        super().__init__(info_root, bev_dataset_root, trans_threshold=(-pos_dist_thres / 2.0, pos_dist_thres / 2.0))
        self.database_root_list = database_root_list
        self.query_root_list = query_root_list
        self.n_pos = n_pos
        self.n_neg = n_neg
        self.neg_dist_thres = neg_dist_thres
        self.pos_dist_thres = pos_dist_thres
        self.desc_dim = desc_dim
        self.augmentation = augmentation
        self.l_enable = l_enable
        self.c_enable = c_enable

        self.len_per_seq = [0]
        self.query_len_per_seq = [0]
        self.dataset_len_per_seq = [0]
        for cur_info_file in info_root:
            with open(cur_info_file, 'rb') as f:
                self.len_per_seq.append(len(pickle.load(f)))

        assert len(self.database_root_list) != 0, print("Database root list is empty!")
        self.database_index_n_pos = np.load(self.database_root_list[0])
        self.dataset_len_per_seq.append(self.database_index_n_pos.shape[0])
        for i in range(1, len(self.database_root_list)):
            database_index_n_pos = np.load(self.database_root_list[i])
            database_index_n_pos[:, 0] = database_index_n_pos[:, 0] + self.len_per_seq[i]
            self.database_index_n_pos = np.concatenate([self.database_index_n_pos, database_index_n_pos], axis=0)
            self.dataset_len_per_seq.append(self.database_index_n_pos.shape[0])
        assert len(self.query_root_list) != 0, print("Query root list is empty!")
        self.query_index_n_pos = np.load(self.query_root_list[0])
        self.query_len_per_seq.append(self.query_index_n_pos.shape[0])
        for i in range(1, len(query_root_list)):
            query_index_n_pos = np.load(self.query_root_list[i])
            query_index_n_pos[:, 0] = query_index_n_pos[:, 0] + self.len_per_seq[i]
            self.query_index_n_pos = np.concatenate([self.query_index_n_pos, query_index_n_pos], axis=0)
            self.query_len_per_seq.append(self.query_index_n_pos.shape[0])

        self.latent_vectors = np.zeros([len(self.database_index_n_pos) + len(self.query_index_n_pos), self.desc_dim])
        self.is_batch_hard_mining = False

        self.pos_index = list()
        for i in range(len(self.len_per_seq) - 1):
            knn = NearestNeighbors()
            knn.fit(self.database_index_n_pos[self.dataset_len_per_seq[i]:self.dataset_len_per_seq[i + 1], 1:])
            dist, pos_index_array = knn.radius_neighbors(
                self.query_index_n_pos[self.query_len_per_seq[i]:self.query_len_per_seq[i + 1], 1:],
                radius=self.pos_dist_thres,
                return_distance=True)
            self.pos_index.extend(list(pos_index_array + sum(self.dataset_len_per_seq[:i + 1])))
        for i, posi in enumerate(self.pos_index):
            # pos_index = np.sort(posi[dist[i] != 0.])
            pos_index = np.sort(posi)
            self.pos_index[i] = pos_index

        self.neg_index = list()
        for i in range(len(self.len_per_seq) - 1):
            knn = NearestNeighbors()
            knn.fit(self.database_index_n_pos[self.dataset_len_per_seq[i]:self.dataset_len_per_seq[i + 1], 1:])
            potential_positives = list(knn.radius_neighbors(
                self.query_index_n_pos[self.query_len_per_seq[i]:self.query_len_per_seq[i + 1], 1:],
                radius=self.neg_dist_thres,
                return_distance=False))
            for pos in potential_positives:
                self.neg_index.append(np.setdiff1d(np.arange(self.dataset_len_per_seq[i + 1] - self.dataset_len_per_seq[i]), pos, assume_unique=True) + sum(self.dataset_len_per_seq[:i+1]))

    def __len__(self):
        return len(self.query_index_n_pos)
        # return 38633

    def __getitem__(self, index):
        # if index > 20035:
        #     while index > 20035:
        #         index = index - 20036

        img_list = list()
        c_l_list = list()
        lidar_points = list()
        l_bev_list = list()
        rot_angle_list = list()

        query_index_in_info = self.query_index_n_pos[index, 0].astype(int)
        query_img, query_intr, query_c_l, query_lidar, query_l_bev = self.load_data(query_index_in_info, self.l_enable, self.c_enable)
        if self.augmentation:
            # query_l_bev, query_r_bev = self.translate_polar_bev(query_l_bev)
            query_l_bev, rot_angle = self.rotate_polar_bev(query_l_bev, self.l_enable)
            # query_l_bev, rot_angle = self.rotate_cartesian_bev(query_l_bev, self.l_enable)
            rot_angle_list.append(rot_angle)
        if self.l_enable:
            l_bev_list.append(query_l_bev)
        if self.c_enable:
            img_list.append(query_img)
            c_l_list.extend(query_c_l)
            lidar_points.append(query_lidar)

        if self.pos_index[index].shape[0] == 0:
            return None
        pos_sample = np.random.choice(self.pos_index[index], self.n_pos).astype(int)
        pos_index_in_info = self.database_index_n_pos[pos_sample, 0].astype(int)
        for i in range(len(pos_index_in_info)):
            img, _, c_l, lidar, l_bev = self.load_data(pos_index_in_info[i], self.l_enable, self.c_enable)
            if self.c_enable:
                img_list.append(img)
                c_l_list.extend(c_l)
                lidar_points.append(lidar)
            if self.l_enable:
                l_bev_list.append(l_bev)

        if self.is_batch_hard_mining:
            query_in_seq_idx = 0
            for i, seq_len in enumerate(self.query_len_per_seq):
                if index < seq_len:
                    query_in_seq_idx = i - 1
            query_index = index + self.database_index_n_pos.shape[0] + sum(self.query_len_per_seq[:query_in_seq_idx])
            query_des = torch.tensor(self.latent_vectors[query_index, :])
            neg_sample = self.latent_vectors[np.array(self.neg_index[index]), :]
            neg_des = torch.tensor(neg_sample)
            dist = - torch.norm(query_des[None, :] - neg_des, dim=1) + 0.5
            result = dist.topk(self.n_neg, largest=True)
            neg_dist, neg_idx_in_sample = result.values, result.indices
            neg_idx = np.array(self.neg_index[index])[neg_idx_in_sample]
        else:
            neg_idx = np.random.choice(self.neg_index[index], self.n_neg).astype(int)
        neg_index_in_info = self.database_index_n_pos[neg_idx, 0].astype(int)
        for i in range(len(neg_index_in_info)):
            img, _, c_l, lidar, l_bev = self.load_data(neg_index_in_info[i], self.l_enable, self.c_enable)
            if self.c_enable:
                img_list.append(img)
                c_l_list.extend(c_l)
                lidar_points.append(lidar)
            if self.l_enable:
                l_bev_list.append(l_bev)

        if self.l_enable:
            l_bev_tensor = torch.stack(l_bev_list, dim=0)
        else:
            l_bev_tensor = torch.tensor(1)
        if self.c_enable:
            img_tensor = torch.stack(img_list, dim=0)
            intr_tensor = torch.stack(query_intr, dim=0)
            c_l_tensor = torch.stack(c_l_list, dim=0)
            img_metas = dict()
            img_metas['intr'] = intr_tensor
            img_metas['c_l'] = c_l_tensor
            img_metas['img_size'] = torch.tensor([1232, 1616])
            img_metas['rot_angle'] = torch.tensor(rot_angle_list).to(dtype=torch.float32)
            lidar_tensor = torch.stack(lidar_points, dim=0)
        else:
            img_tensor = torch.tensor(1)
            img_metas = torch.tensor(1)
            lidar_tensor = torch.tensor(1)
        r_bev_tensor = torch.tensor(1)

        res_dict = dict({'image': img_tensor, 'img_metas': img_metas, 'lidar': lidar_tensor,
                         'lidar_bev': l_bev_tensor, 'radar_bev': r_bev_tensor})
        return res_dict

    def update_latent_vectors(self, vecs_filepath):
        latent_vectors = pickle.load(open(vecs_filepath, 'rb'))
        latent_vectors_full = np.zeros([len(self.database_index_n_pos) + len(self.query_index_n_pos), self.desc_dim])
        for i in range(len(latent_vectors)):
            latent_vectors_full[i, :] = latent_vectors[i]
        self.latent_vectors = latent_vectors_full
        self.is_batch_hard_mining = True


class QueryDataset(BaseDataset):
    def __init__(self, info_root, bev_dataset_root, database_root_list, query_root_list, non_triv_pos_dist_thres,
                 l_enable=True, c_enable=True):
        super().__init__(info_root, bev_dataset_root)
        self.database_root_list = database_root_list
        self.query_root_list = query_root_list
        self.positives = None
        self.non_triv_pos_dist_thres = non_triv_pos_dist_thres
        self.l_enable = l_enable
        self.c_enable = c_enable

        self.len_per_seq = [0]
        self.query_len_per_seq = [0]
        self.dataset_len_per_seq = [0]
        for cur_info_file in info_root:
            with open(cur_info_file, 'rb') as f:
                self.len_per_seq.append(len(pickle.load(f)))

        # assert len(self.database_root_list) != 0, print("Database root list is empty!")
        if len(self.database_root_list) != 0:
            self.database_index_n_pos = np.load(self.database_root_list[0])
            self.dataset_len_per_seq.append(self.database_index_n_pos.shape[0])
            for i in range(1, len(self.database_root_list)):
                database_index_n_pos = np.load(self.database_root_list[i])
                database_index_n_pos[:, 0] = database_index_n_pos[:, 0] + self.len_per_seq[i]
                self.database_index_n_pos = np.concatenate([self.database_index_n_pos, database_index_n_pos], axis=0)
                self.dataset_len_per_seq.append(self.database_index_n_pos.shape[0])
        # assert len(self.query_root_list) != 0, print("Query root list is empty!")
        if len(self.query_root_list) != 0:
            self.query_index_n_pos = np.load(self.query_root_list[0])
            self.query_len_per_seq.append(self.query_index_n_pos.shape[0])
            for i in range(1, len(query_root_list)):
                query_index_n_pos = np.load(self.query_root_list[i])
                query_index_n_pos[:, 0] = query_index_n_pos[:, 0] + self.len_per_seq[i]
                self.query_index_n_pos = np.concatenate([self.query_index_n_pos, query_index_n_pos], axis=0)
                self.query_len_per_seq.append(self.query_index_n_pos.shape[0])

        self.dataset_index_n_pos = np.concatenate([self.database_index_n_pos, self.query_index_n_pos], axis=0)
        self.num_db = self.database_index_n_pos.shape[0]
        self.num_query = self.query_index_n_pos.shape[0]

    def __len__(self):
        return len(self.dataset_index_n_pos)

    def __getitem__(self, index):
        img_list = list()
        intr_list = list()
        c_l_list = list()
        lidar_points = list()
        l_bev_list = list()
        index_in_info = self.dataset_index_n_pos[index, 0].astype(int)
        # if index > self.num_db:
        #     if 'fog_0.0128' not in self.lidar_bev_root:
        #         self.lidar_bev_root = self.lidar_bev_root + '_fog_0.0128'
        img, intr, c_l, lidar, l_bev = self.load_data(index_in_info, self.l_enable, self.c_enable)
        if self.c_enable:
            img_list.append(img)
            intr_list.extend(intr)
            c_l_list.extend(c_l)
            lidar_points.append(lidar)
        if self.l_enable:
            l_bev_list.append(l_bev)

        if self.c_enable:
            img_tensor = torch.stack(img_list, dim=0)
            intr_tensor = torch.stack(intr_list, dim=0)
            c_l_tensor = torch.stack(c_l_list, dim=0)
            img_metas = dict()
            img_metas['intr'] = intr_tensor
            img_metas['c_l'] = c_l_tensor
            img_metas['img_size'] = torch.tensor([1232, 1616])
            lidar_tensor = torch.stack(lidar_points, dim=0)
        else:
            img_tensor = torch.tensor(1)
            img_metas = torch.tensor(1)
            lidar_tensor = torch.tensor(1)
        if self.l_enable:
            l_bev_tensor = torch.stack(l_bev_list, dim=0)
        else:
            l_bev_tensor = torch.tensor(1)
        r_bev_tensor = torch.tensor(1)

        res_dict = dict({'image': img_tensor, 'img_metas': img_metas, 'lidar': lidar_tensor,
                         'lidar_bev': l_bev_tensor, 'radar_bev': r_bev_tensor})
        return res_dict

    def get_positives(self):
        if self.positives is None:
            knn = NearestNeighbors()
            dataset = np.ascontiguousarray(self.dataset_index_n_pos[:self.num_db, 1:])
            knn.fit(dataset)
            self.positives = list(knn.radius_neighbors(self.dataset_index_n_pos[self.num_db:, 1:],
                                                       radius=self.non_triv_pos_dist_thres,
                                                       return_distance=False))
        return self.positives

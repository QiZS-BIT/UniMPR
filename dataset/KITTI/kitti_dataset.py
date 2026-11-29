import os
import pickle
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import NearestNeighbors
from PIL import Image
from torchvision.transforms import transforms
import torch.nn.functional as F
import random


class BaseDataset(Dataset):
    def __init__(self, info_root, bev_dataset_root, w=900, h=200, measure_range=80.0, trans_threshold=None):
        super(BaseDataset, self).__init__()
        self.info_root = info_root
        self.bev_dataset_root = bev_dataset_root
        self.lidar_bev_root = os.path.join(self.bev_dataset_root, 'lidar')
        assert os.path.exists(self.lidar_bev_root), print('LiDAR BEV root not exists!')

        self.cam_channels = ['CAM_2']
        resize = [336, 336]
        self.img_transforms = transforms.Compose([
            transforms.Resize(resize, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

        self.infos = self.read_info()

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
        z = torch.linspace(-6.0, 6.0, steps=num_heights, dtype=torch.float32)
        theta_grid, r_grid, z_grid = torch.meshgrid(theta, r, z, indexing='ij')
        x_coords = r_grid * torch.cos(theta_grid)
        y_coords = r_grid * torch.sin(theta_grid)
        z_coords = z_grid
        point_cloud_stacked = torch.stack([x_coords, y_coords, z_coords], dim=-1)
        point_cloud = point_cloud_stacked.reshape(-1, 3)
        return point_cloud

    # def load_lidar(self, index):
    #     lidar_filepath = self.infos[index]['lidar_infos']['LIDAR_TOP']['filename']
    #     from dataset.KITTI.utils import load_pc
    #     pc = load_pc(lidar_filepath)[:1000000, :]
    #     pc = torch.from_numpy(pc)
    #     return pc

    def load_bev(self, index):
        cur_info = self.infos[index]
        l_filename = os.path.basename(cur_info['lidar_infos']['LIDAR_TOP']['filename']).split('.')[0] + '_' + cur_info['sequence_name'] + '.png'
        l_bev_filepath = os.path.join(self.lidar_bev_root, l_filename)

        l_bev = cv2.imread(l_bev_filepath, 0)
        l_bev = (l_bev.astype(np.float32)) / 256
        l_bev = l_bev[np.newaxis, :, :].repeat(3, 0)
        l_bev = torch.from_numpy(l_bev)
        return l_bev

    def load_img_metas(self, index):
        # extrinsics = list()
        intrinsics = list()
        C_L = list()
        for channel in self.cam_channels:
            if channel == 'CAM_2':
                cam_intr = torch.from_numpy(np.array([[7.188560000000e+02, 0, 6.071928000000e+02], [0, 7.188560000000e+02, 1.852157000000e+02], [0, 0, 1]])).to(dtype=torch.float32)
            else:
                cam_intr = None
            intrinsics.append(cam_intr)

            if channel == 'CAM_2':
                T_cam0_velo = np.array([[4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
                                        [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
                                        [9.999738645903e-01, 4.859485810390e-04, -7.206933692422e-03, -2.921968648686e-01],
                                        [0, 0, 0, 1]])
                T_cam2_cam0 = np.array([[1, 0, 0, 0.06],
                                        [0, 1, 0, 0],
                                        [0, 0, 1, 0],
                                        [0, 0, 0, 1]])
                C2L = np.dot(T_cam2_cam0, T_cam0_velo)
            else:
                C2L = None
            C2L = torch.from_numpy(C2L).to(dtype=torch.float32)
            C_L.append(C2L)
        return intrinsics, C_L


class QueryDataset(BaseDataset):
    def __init__(self, info_root, bev_dataset_root, query_root_list, non_triv_pos_dist_thres, l_enable=True, c_enable=True):
        super().__init__(info_root, bev_dataset_root)
        self.query_root_list = query_root_list
        self.non_triv_pos_dist_thres = non_triv_pos_dist_thres
        self.l_enable = l_enable
        self.c_enable = c_enable

        assert len(self.query_root_list) != 0, print("Query root list is empty!")
        self.query_index_n_pos = np.load(self.query_root_list[0])
        for i in range(1, len(query_root_list)):
            query_index_n_pos = np.load(self.query_root_list[i])
            self.query_index_n_pos = np.concatenate([self.query_index_n_pos, query_index_n_pos], axis=0)

    def __len__(self):
        return len(self.query_index_n_pos)

    def __getitem__(self, index):
        img_list = list()
        intr_list = list()
        c_l_list = list()
        lidar_points = list()
        l_bev_list = list()
        index_in_info = self.query_index_n_pos[index, 0].astype(int)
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
            img_metas['img_size'] = torch.tensor([1241, 376])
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

    def get_positives(self, index):
        knn = NearestNeighbors()
        dataset = np.ascontiguousarray(self.query_index_n_pos[:index - 100, 1:])
        knn.fit(dataset)
        positives = list(knn.radius_neighbors(self.query_index_n_pos[index:index+1, 1:],
                                              radius=self.non_triv_pos_dist_thres,
                                              return_distance=False))
        return positives

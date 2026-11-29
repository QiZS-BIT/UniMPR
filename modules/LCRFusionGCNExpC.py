import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.gaussian_utils import GaussianRenderer, polar_quantizer
from modules.netvlad import NetVLADLoupe
from torchvision.models.resnet import resnet18
from config.paths import load_dinov3_vits16


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, num_feats, row_num_embed=50, col_num_embed=50):
        super(LearnedPositionalEncoding, self).__init__()
        self.row_embed = nn.Embedding(row_num_embed, num_feats)
        self.col_embed = nn.Embedding(col_num_embed, num_feats)

    def forward(self, mask):
        h, w = mask.shape[-2:]
        x = torch.arange(w, device=mask.device)
        y = torch.arange(h, device=mask.device)
        x_embed = self.col_embed(x)
        y_embed = self.row_embed(y)
        pos = torch.cat(
            (x_embed.unsqueeze(0).repeat(h, 1, 1), y_embed.unsqueeze(1).repeat(1, w, 1)),
            dim=-1,
        ).permute(2, 0, 1).unsqueeze(0).repeat(mask.shape[0], 1, 1, 1)
        return pos


class LCRFusionGCNExpC(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.num_channels = 384
        self.encoder = load_dinov3_vits16(pretrained=True)

        self.embed_dims = 64
        self.opacity_filter = 0.01
        self.gs_render = GaussianRenderer(self.embed_dims, self.opacity_filter)
        self.linear_dino = nn.Linear(self.num_channels, self.embed_dims)
        self.mlp_opacity = nn.Sequential(
            nn.Linear(self.embed_dims, self.embed_dims),
            nn.ReLU(True),
            nn.Linear(self.embed_dims, 1),
            nn.Tanh(),
        )
        self.layer_c = copy.deepcopy(pretrained.layer2)
        self.pos_emb_c = LearnedPositionalEncoding(64, 7, 29)
        self.net_vlad_c = NetVLADLoupe(
            feature_size=128, cluster_size=32, output_dim=256, gating=True, add_batch_norm=False
        )

    def forward(self, img, anchor_points, meta, l_bev, r_bev):
        batch = img.shape[0]
        img = img.view(img.shape[0] * img.shape[1], img.shape[2], 3, img.shape[4], img.shape[5])
        anchor_points = anchor_points.view(anchor_points.shape[0] * anchor_points.shape[1], anchor_points.shape[-2], 3)

        token, feat = self.encoder_forward(img)
        if meta["img_size"][0][0] == 1232:
            feat = torch.rot90(feat, k=-1, dims=[3, 4])
        anchor_points_pixel, cam_mask = self.point_sampling(anchor_points, meta, feat.shape[-1])
        features = self.sample_features(feat, anchor_points_pixel, cam_mask)
        features_embed = self.linear_dino(features)
        if "rot_angle" in meta:
            for index in range(batch):
                theta = meta["rot_angle"][index] * 2 * torch.pi
                cos_theta = torch.cos(theta)
                sin_theta = torch.sin(theta)
                rotation_matrix = torch.tensor([
                    [cos_theta.item(), -sin_theta.item(), 0],
                    [sin_theta.item(), cos_theta.item(), 0],
                    [0, 0, 1],
                ], device=anchor_points.device)
                anchor_points[index * 12, :, :] = torch.matmul(anchor_points[index * 12, :, :], rotation_matrix.T)
        xyz_polar = polar_quantizer(anchor_points)
        opacities = self.mlp_opacity(features_embed)
        cov_precomp = torch.tensor(
            [1.0000e-04, 0.0000e+00, 0.0000e+00, 1.0000e-04, 0.0000e+00, 1.0000e-04],
            device=features_embed.device, dtype=features_embed.dtype,
        )
        cov_precomp = cov_precomp.unsqueeze(0).unsqueeze(0).repeat(img.shape[0], anchor_points.shape[-2], 1)
        feat_c_bev, num_gaussians = self.gs_render(features_embed, xyz_polar, cov_precomp, opacities)
        feat_c_bev = feat_c_bev.flip(dims=[-2])
        feat_c_bev = self.layer_c(feat_c_bev)

        feat_shape = feat_c_bev.shape
        bev_mask = torch.zeros(
            (feat_shape[0], feat_shape[2], feat_shape[3]),
            device=feat_c_bev.device, dtype=feat_c_bev.dtype,
        )
        feat_c_bev = feat_c_bev + self.pos_emb_c(bev_mask)
        feat_c_bev = feat_c_bev.flatten(2).permute(0, 2, 1)

        descriptor_c = F.normalize(self.net_vlad_c(feat_c_bev), dim=1)
        return descriptor_c, descriptor_c, descriptor_c, descriptor_c

    @classmethod
    def create(cls, weights=None):
        pretrained = resnet18(weights=weights) if weights is not None else resnet18()
        return cls(pretrained)

    def encoder_forward(self, img):
        batch, views, channels, height, width = img.shape
        img = img.view(batch * views, channels, height, width)
        tokens, hw_tuple = self.encoder.prepare_tokens_with_masks(img, None)
        hidden = [tokens]
        rope = [hw_tuple]
        with torch.no_grad():
            for blk in self.encoder.blocks[:-4]:
                rope_sincos = [self.encoder.rope_embed(H=h, W=w) for h, w in rope] if self.encoder.rope_embed is not None else [None]
                hidden = blk(hidden, rope_sincos)
        hidden[0] = hidden[0].detach()
        for blk in self.encoder.blocks[-4:]:
            rope_sincos = [self.encoder.rope_embed(H=h, W=w) for h, w in rope] if self.encoder.rope_embed is not None else [None]
            hidden = blk(hidden, rope_sincos)
        x_norm = self.encoder.norm(hidden[0])
        patches = x_norm[:, self.encoder.n_storage_tokens + 1:]
        features = patches.reshape((batch, views, height // 16, width // 16, self.num_channels)).permute(0, 1, 4, 2, 3)
        return x_norm[:, : self.encoder.n_storage_tokens + 1], features

    @staticmethod
    def point_sampling(reference_points, img_metas, fmap_size):
        import numpy as np
        img_metas["c_l"] = img_metas["c_l"].reshape(-1, img_metas["intr"].shape[1], 4, 4)
        img_metas["intr"] = img_metas["intr"][0:1, :, :, :].repeat(img_metas["c_l"].shape[0], 1, 1, 1)
        img_metas["intr"][..., 0, 0] *= (fmap_size / img_metas["img_size"][0][0])
        img_metas["intr"][..., 0, 2] *= (fmap_size / img_metas["img_size"][0][0])
        img_metas["intr"][..., 1, 1] *= (fmap_size / img_metas["img_size"][0][1])
        img_metas["intr"][..., 1, 2] *= (fmap_size / img_metas["img_size"][0][1])
        lidar2img_extr = reference_points.new_tensor(img_metas["c_l"])
        lidar2img_intr = reference_points.new_tensor(img_metas["intr"])
        reference_points = torch.cat((reference_points, torch.ones_like(reference_points[..., :1])), -1)
        batch, num_query = reference_points.size()[:2]
        num_cam = lidar2img_extr.size(1)
        reference_points = reference_points.view(batch, 1, num_query, 4).repeat(1, num_cam, 1, 1).unsqueeze(-1)
        lidar2img_extr = lidar2img_extr.view(batch, num_cam, 1, 4, 4).repeat(1, 1, num_query, 1, 1)
        lidar2img_intr = lidar2img_intr.view(batch, num_cam, 1, 3, 3).repeat(1, 1, num_query, 1, 1)
        reference_points_cam = torch.matmul(lidar2img_extr.to(torch.float32), reference_points.to(torch.float32)).squeeze(-1)[..., 0:3]
        eps = 1e-5
        cam_mask = (reference_points_cam[..., 2:3] > eps)
        reference_points_pixel = torch.matmul(
            lidar2img_intr.to(torch.float32), reference_points_cam.to(torch.float32).unsqueeze(-1)
        ).squeeze(-1)
        reference_points_pixel = reference_points_pixel[..., 0:2] / torch.maximum(
            reference_points_pixel[..., 2:3], torch.ones_like(reference_points_pixel[..., 2:3]) * eps
        )
        reference_points_pixel[..., 0] /= fmap_size
        reference_points_pixel[..., 1] /= fmap_size
        cam_mask = (cam_mask & (reference_points_pixel[..., 1:2] > 0.0)
                    & (reference_points_pixel[..., 1:2] < 1.0)
                    & (reference_points_pixel[..., 0:1] < 1.0)
                    & (reference_points_pixel[..., 0:1] > 0.0))
        cam_mask = cam_mask.new_tensor(np.nan_to_num(cam_mask.cpu().numpy()))
        return reference_points_pixel, cam_mask.squeeze(-1)

    @staticmethod
    def sample_features(feature_maps, pixel_coords, valid_masks):
        batch, cameras, channels, height, width = feature_maps.shape
        num_points = pixel_coords.shape[2]
        grid = pixel_coords * 2.0 - 1.0
        grid = grid.masked_fill(~valid_masks.unsqueeze(-1), 2.0).view(batch * cameras, num_points, 1, 2)
        sampled = F.grid_sample(
            feature_maps.view(batch * cameras, channels, height, width),
            grid, mode="bilinear", padding_mode="zeros", align_corners=True,
        ).squeeze(-1).permute(0, 2, 1).view(batch, cameras, num_points, channels)
        num_valid = valid_masks.sum(dim=1, keepdim=True).float().clamp(min=1).permute(0, 2, 1)
        return sampled.sum(dim=1) / num_valid

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from modules.netvlad import NetVLADLoupe
from torchvision.models.resnet import resnet18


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


class LCRFusionGCNExpR(nn.Module):
    """Polar radar branch. Input BEV is 50 x 225."""

    def __init__(self, pretrained):
        super().__init__()
        self.conv1_r = copy.deepcopy(pretrained.conv1)
        self.bn1_r = copy.deepcopy(pretrained.bn1)
        self.maxpool1_r = copy.deepcopy(pretrained.maxpool)
        self.layer1_r = copy.deepcopy(pretrained.layer1)
        self.layer2_r = copy.deepcopy(pretrained.layer2)
        self.pos_emb_r = LearnedPositionalEncoding(64, 7, 29)
        self.net_vlad_r = NetVLADLoupe(
            feature_size=128, cluster_size=32, output_dim=256, gating=True, add_batch_norm=False
        )

    def forward(self, img, anchor_points, meta, l_bev, r_bev):
        r_bev = r_bev.view(r_bev.shape[0] * r_bev.shape[1], 3, 50, 225)
        feat_r_bev = self.conv1_r(r_bev)
        feat_r_bev = self.bn1_r(feat_r_bev)
        feat_r_bev = self.maxpool1_r(feat_r_bev)
        feat_r_bev = self.layer1_r(feat_r_bev)
        feat_r_bev = self.layer2_r(feat_r_bev)

        feat_shape = feat_r_bev.shape
        bev_mask = torch.zeros(
            (feat_shape[0], feat_shape[2], feat_shape[3]),
            device=feat_r_bev.device, dtype=feat_r_bev.dtype,
        )
        feat_r_bev = feat_r_bev + self.pos_emb_r(bev_mask)
        feat_r_bev = feat_r_bev.flatten(2).permute(0, 2, 1)

        descriptor_r = F.normalize(self.net_vlad_r(feat_r_bev), dim=1)
        return descriptor_r, descriptor_r, descriptor_r, descriptor_r

    @classmethod
    def create(cls, weights=None):
        pretrained = resnet18(weights=weights) if weights is not None else resnet18()
        return cls(pretrained)

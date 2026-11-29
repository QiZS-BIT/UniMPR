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
        self.num_feats = num_feats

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


class LCRFusionGCNExpL(nn.Module):
    def __init__(self, pretrained):
        super().__init__()
        self.conv1_l = pretrained.conv1
        self.bn1_l = pretrained.bn1
        self.maxpool1_l = pretrained.maxpool
        self.layer1_l = pretrained.layer1
        self.layer2_l = pretrained.layer2
        self.layer3_l = pretrained.layer3
        self.layer4_l = pretrained.layer4
        self.pos_emb_l = LearnedPositionalEncoding(256, 7, 29)
        self.net_vlad_l = NetVLADLoupe(
            feature_size=512, cluster_size=64, output_dim=256, gating=True, add_batch_norm=False
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, img, anchor_points, meta, l_bev, r_bev):
        l_bev = l_bev.view(l_bev.shape[0] * l_bev.shape[1], 3, 200, 900)
        feat_l_bev = self.conv1_l(l_bev)
        feat_l_bev = self.bn1_l(feat_l_bev)
        feat_l_bev = self.relu(feat_l_bev)
        feat_l_bev = self.maxpool1_l(feat_l_bev)
        feat_l_bev = self.layer1_l(feat_l_bev)
        feat_l_bev = self.layer2_l(feat_l_bev)
        feat_l_bev = self.layer3_l(feat_l_bev)
        feat_l_bev = self.layer4_l(feat_l_bev)

        feat_l_bev_shape = feat_l_bev.shape
        bev_mask_l = torch.zeros(
            (feat_l_bev_shape[0], feat_l_bev_shape[2], feat_l_bev_shape[3]),
            device=feat_l_bev.device, dtype=feat_l_bev.dtype,
        )
        feat_l_bev = feat_l_bev + self.pos_emb_l(bev_mask_l)
        feat_l_bev = feat_l_bev.flatten(2).permute(0, 2, 1)

        descriptor_l = F.normalize(self.net_vlad_l(feat_l_bev), dim=1)
        return descriptor_l, descriptor_l, descriptor_l, descriptor_l

    @classmethod
    def create(cls, weights=None):
        pretrained = resnet18(weights=weights) if weights is not None else resnet18()
        return cls(pretrained)

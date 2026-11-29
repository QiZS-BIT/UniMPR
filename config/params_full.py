import os

from config.params_boreas import ModelParams as BoreasParams
from config.params_kitti import ModelParams as KittiParams
from config.params_mulran import ModelParams as MulranParams
from config.params_nclt import ModelParams as NcltParams
from config.params_nusc import ModelParams as NuscParams
from config.params_oxford import ModelParams as OxfordParams
from config.paths import output_root, repo_root


def _flag(name, default=True):
    value = os.environ.get(name)
    if value is None:
        return default
    return value not in ("0", "false", "False", "no", "NO")


class ModelParamsFull:
    def __init__(self):
        self.l_enable = _flag("UNIMPR_L_ENABLE", True)
        self.c_enable = _flag("UNIMPR_C_ENABLE", True)
        self.r_enable = _flag("UNIMPR_R_ENABLE", True)
        self.modality_dropout = float(os.environ.get("UNIMPR_MODALITY_DROPOUT", "0"))

        self.nusc_param = NuscParams()
        self.mulran_param = MulranParams()
        self.nclt_param = NcltParams()
        self.oxford_param = OxfordParams()
        self.boreas_param = BoreasParams()
        self.kitti_param = KittiParams()

        default_ckpt = os.path.join(repo_root(), "weights", "pretrained.pth.tar")
        if not os.path.isfile(default_ckpt):
            default_ckpt = ""
        self.checkpoint_path = os.environ.get("UNIMPR_CHECKPOINT", default_ckpt)
        self.training_root = os.environ.get("UNIMPR_TRAINING_ROOT", os.path.join(output_root(), "run"))
        self.pretrain_l = os.environ.get("UNIMPR_PRETRAIN_L", "")
        self.pretrain_r = os.environ.get("UNIMPR_PRETRAIN_R", "")
        self.pretrain_c = os.environ.get("UNIMPR_PRETRAIN_C", "")

        self.pos_num = 1
        self.neg_num = 10
        self.resume_checkpoint = os.environ.get("UNIMPR_RESUME", "1" if self.checkpoint_path else "0") == "1"
        self.resume_epoch = int(os.environ.get("UNIMPR_RESUME_EPOCH", "0"))
        self.learning_rate = 5e-5
        self.loss_margin = 0.5
        self.num_workers = 1
        self.batch_size = 8
        self.num_test_workers = 8
        self.test_batch_size = 1
        self.output_dim = 1024
        self.descriptor_dim = 1024
        self.epochs = 0

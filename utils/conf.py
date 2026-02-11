# utils/conf.py  (RELFG-only, no midlevel)

import os
import argparse
import yaml
import numpy as np
import torch
import random
import torch.backends.cudnn as cudnn
from easydict import EasyDict as edict


parser = argparse.ArgumentParser(description="PyTorch Training (RELFG-only)")


def str2bool(v):
    return v.lower() in ("true", "1")


def parser2dict():
    config, _ = parser.parse_known_args()
    cfg = edict(config.__dict__)
    return edict(cfg)


def _merge_a_into_b(a, b):
    """Merge config dictionary a into config dictionary b."""
    if type(a) is not edict:
        return
    for k, v in a.items():
        if type(v) is edict:
            if k not in b:
                b[k] = edict()
            _merge_a_into_b(a[k], b[k])
        else:
            b[k] = v


def print_conf(opt):
    message = ""
    message += "----------------- Options ---------------\n"
    for k, v in sorted(vars(opt).items()):
        message += "{:>25}: {:<30}\n".format(str(k), str(v))
    message += "----------------- End -------------------"
    return message


def cfg_from_file(cfg):
    filename = cfg.config
    with open(filename, "r") as f:
        yaml_cfg = edict(yaml.safe_load(f))
    _merge_a_into_b(yaml_cfg, cfg)
    return cfg


def get_config():
    # args from argparser
    cfg = parser2dict()
    cfg = cfg_from_file(cfg)

    # normalize mixmethod (yaml can contain "snapmix" or "a,b")
    if "mixmethod" in cfg:
        cfg["mixmethod"] = cfg["mixmethod"].split(",")
        if len(cfg["mixmethod"]) == 1:
            cfg["mixmethod"] = cfg["mixmethod"][0]

    # epochs -> lrstep defaults (kept from your original)
    if cfg["epochs"] == 300:
        cfg["lrstep"] = [150, 225, 270]
    if cfg["epochs"] == 100:
        cfg["lrstep"] = [40, 70]

    # dataset-specific behavior (kept)
    if cfg.dataset in ["iNaturalist18", "places365"]:
        cfg["pretrained"] = 0
        cfg["lr_group"] = [cfg.lr, cfg.lr]
        cfg["lrstep"] = "none"
        cfg["lrscheduler"] = "CosineAnnealingLR"

    if cfg.dataset in ["nabirds", "cub"]:
        cfg["warp"] = False

    # ---------------- RELFG-ONLY ENFORCEMENT ----------------
    cfg["exp_name"] = "RELFG"          # no DTRG naming
    cfg["midlevel"] = False            # force OFF globally
    cfg["train_proc"] = "relfg"        # so get_proc can route to relfg trainers
    cfg["test_proc"] = "relfg"

    # if user forgot this flag, enable it (RELFG-only project)
    cfg["use_relfg"] = True

    # backward compatibility: allow configs that still use start_dtrg
    if "start_relfg" not in cfg and "start_dtrg" in cfg:
        cfg["start_relfg"] = cfg["start_dtrg"]

    return cfg


def set_env(cfg):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    torch.backends.cudnn.benchmark = bool(getattr(cfg, "cudnn", False))
    cudnn.deterministic = True

    os.environ["NUMEXPR_MAX_THREADS"] = "16"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu_ids)


# ----------------------------------------------------------------------------------------
# base
parser.add_argument("-j", "--workers", default=8, type=int, metavar="N",
                    help="number of data loading workers")
parser.add_argument("-b", "--batch_size", default=16, type=int, metavar="N",
                    help="mini-batch size")
parser.add_argument("--gpu_ids", type=str, default="0",
                    help="gpu ids: e.g. 0 or 0,1,2. use -1 for CPU")
parser.add_argument("--weightfile", default=None, type=str, metavar="PATH",
                    help="path to model (default: none)")
parser.add_argument("-e", "--evaluate", dest="evaluate", action="store_true",
                    help="evaluate model on validation set")
parser.add_argument("--seed", default=0, type=int, help="random seed")
parser.add_argument("--config", default="config/comm.yml", type=str, help="config yaml")

# train
parser.add_argument("--momentum", default=0.9, type=float, metavar="M", help="momentum")
parser.add_argument("--weight-decay", "--wd", default=1e-4, type=float, metavar="W",
                    help="weight decay")
parser.add_argument("--resume", default="", type=str, metavar="path",
                    help="path to latest checkpoint")
parser.add_argument("--epochs", default=100, type=int, metavar="N", help="total epochs")
parser.add_argument("--lr", "--learning-rate", default=0.01, type=float, metavar="LR",
                    help="initial learning rate")
parser.add_argument("--pretrained", default=1, type=float, help="use pretrained backbone")

# other
parser.add_argument("--mixmethod", default="baseline", type=str,
                    help="baseline | snapmix | mixup | cutmix | ...")
parser.add_argument("--netname", default="resnet50", type=str, help="backbone")
parser.add_argument("--prob", type=float, default=1.0, help="mix probability")
parser.add_argument("--beta", type=float, default=1.0, help="mix beta (for beta dist)")
parser.add_argument("--dataset", default="cub", type=str, help="dataset")
parser.add_argument("--cropsize", default=448, type=int, metavar="N", help="crop size")
parser.add_argument("--train_proc", default="relfg", type=str, help="train procedure name")
parser.add_argument("--test_proc", default="relfg", type=str, help="test procedure name")
parser.add_argument("--start_eval", default=-1, type=int, metavar="N", help="start eval epoch")
parser.add_argument("--iteral", type=int, default=1000, help="checkpoint saving interval")

# ---------------- RELFG (loss) ----------------
parser.add_argument("--start_relfg", default=1, type=int, metavar="N",
                    help="start epoch for RELFG loss")
parser.add_argument("--ocl", dest="ocl", action="store_true",
                    help="enable online center loss term")
parser.add_argument("--weight_cent", type=float, default=1e-3,
                    help="weight for center loss term")

parser.add_argument("--graph", dest="graph", action="store_true",
                    help="enable relation regularization")
parser.add_argument("--distmethod", default="eu", type=str,
                    help="distance: eu | kl")
parser.add_argument("--tau", type=float, default=1.0,
                    help="temperature for similarity")
parser.add_argument("--eta", type=float, default=1.0,
                    help="weight for similarity distance")

# ---------------- RELFG-GNN (your method) ----------------
parser.add_argument("--use_relfg", dest="use_relfg", action="store_true",
                    help="enable RELFG-Net (GNN-refined relations)")
parser.add_argument("--relfg_topk", type=int, default=10,
                    help="top-k neighbors for class graph adjacency")
parser.add_argument("--relfg_layers", type=int, default=2,
                    help="number of GNN layers for RELFG")
parser.add_argument("--relfg_dropout", type=float, default=0.1,
                    help="dropout inside RELFG GNN")
parser.add_argument("--relfg_hidden", type=int, default=0,
                    help="hidden dim for RELFG GNN (0 = feat_dim)")

# SnapMix / Mix training option used by RELFG_AUG
parser.add_argument("--review_mix_center", dest="review_mix_center", action="store_true",
                    help="use mixed centers for OCL under SnapMix/MixUp")

# label smooth parameter
parser.add_argument("--ls", dest="ls", action="store_true", help="label smoothing")

# online label smooth parameter
parser.add_argument("--ols", dest="ols", action="store_true", help="online label smoothing")

# center loss (separate module) parameters (optional)
parser.add_argument("--cl", dest="cl", action="store_true", help="use CenterLoss module")
parser.add_argument("--lr_cent", type=float, default=0.5, help="lr for CenterLoss module")

# dataset split partition (kept)
parser.add_argument("--partition", type=int, default=1,
                    help="partition for split with `1 <= partition <= 10`")

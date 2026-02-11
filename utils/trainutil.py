# utils/trainutil.py (RELFG-only)

import os
import importlib.util
import torch
import torch.nn as nn


def load_source(module_name: str, file_path: str):
    """Load a Python module from a file path (Python 3.12+ safe)."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -------------------------
# Optimizers
# -------------------------
def get_sgd(params, conf):
    return torch.optim.SGD(
        params,
        lr=float(conf.lr),
        momentum=float(conf.momentum),
        weight_decay=float(conf.weight_decay),
        nesterov=True,
    )


# -------------------------
# Criterion
# -------------------------
def get_criterion(conf):
    reduction = getattr(conf, "reduction", "mean")
    crit_name = getattr(conf, "criterion", "CrossEntropyLoss")
    criterion = eval("nn." + crit_name)(reduction=reduction).cuda()
    return criterion


# -------------------------
# LR schedulers
# -------------------------
def get_multisteplr(optim, conf):
    return torch.optim.lr_scheduler.MultiStepLR(
        optim,
        milestones=list(conf.lrstep),
        gamma=float(conf.lrgamma),
        last_epoch=-1,
    )


def get_CosineAnnealingLR(optim, conf):
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optim,
        T_max=int(conf.epochs),
        eta_min=0,
        last_epoch=-1,
    )


# -------------------------
# Trainer loader (RELFG-only)
# -------------------------
def get_proc(conf):
    """
    Loads trainer functions.

    Expected trainer API (RELFG-only):
      - train(train_loader, model, criterion, optimizer, relfg_mod, conf, epoch, ...)
      - validate(val_loader, model, criterion, conf)
    """

    train_proc = getattr(conf, "train_proc", "comm")
    test_proc = getattr(conf, "test_proc", "comm")

    trainfile = f"{train_proc}_train.py"
    testfile = f"{test_proc}_test.py"

    trainpy = os.path.join("trainer", trainfile)
    testpy = os.path.join("trainer", testfile)

    if not os.path.exists(trainpy):
        raise FileNotFoundError(f"Trainer train file not found: {trainpy}")
    if not os.path.exists(testpy):
        raise FileNotFoundError(f"Trainer test file not found: {testpy}")

    train_mod = load_source("train_mod", trainpy)
    test_mod = load_source("test_mod", testpy)

    if not hasattr(train_mod, "train"):
        raise AttributeError(f"{trainpy} must define function: train(...)")
    if not hasattr(test_mod, "validate"):
        raise AttributeError(f"{testpy} must define function: validate(...)")

    return train_mod.train, test_mod.validate


# -------------------------
# Params grouping
# -------------------------
def get_params(model, conf=None):
    """
    Keeps your original param-group behavior:
      prams_group: ['ftlayer','freshlayer']
      lr_group:    [0.001, 0.01]
    """
    if conf is not None and hasattr(conf, "prams_group"):
        prams_group = conf.prams_group
        lr_group = conf.lr_group
        params = []
        for name, lr in zip(prams_group, lr_group):
            params.append({"params": model.module.get_params(name), "lr": lr})
        return params

    return model.parameters()


# -------------------------
# Final setup
# -------------------------
def get_train_setting(model, conf):
    optim_name = getattr(conf, "optim", "sgd")
    sched_name = getattr(conf, "lrscheduler", "multisteplr")

    criterion = get_criterion(conf)
    optim = eval("get_" + optim_name)(get_params(model, conf), conf)
    scheduler = eval("get_" + sched_name)(optim, conf)

    return criterion, optim, scheduler

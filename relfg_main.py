# main.py (RELFG-only, no midlevel)

import warnings
import time
import logging

import torch
import torch.nn as nn
import networks

from trainer.update_relfg import update_relfg as update_relfg_centers

from utils import (
    get_config,
    set_env,
    set_logger,
    set_outdir,
    get_dataloader,
    get_train_setting,
    load_checkpoint,
    get_proc,
    save_checkpoint,
)

from coding_functions.relfg import RELFG, RELFG_AUG
from coding_functions.label_smooth import LabelSmoothLoss
from coding_functions.online_label_smooth import OnlineLabelSmoothing


def _fmt_hms(seconds: float) -> str:
    seconds = float(seconds)
    h, rem = divmod(seconds, 3600.0)
    m, s = divmod(rem, 60.0)
    return f"{int(h):02d}:{int(m):02d}:{int(s):02d}"


def _safe_lr(optimizer, idx: int, default: float = 0.0) -> float:
    try:
        return float(optimizer.param_groups[idx]["lr"])
    except Exception:
        return float(default)


def main(conf):
    warnings.filterwarnings("ignore")

    # ---------------- Run state ----------------
    best_score = 0.0
    epoch_start = 0

    # ---------------- Data ----------------
    train_loader, val_loader, _ = get_dataloader(conf)
    n_train = len(train_loader.dataset) if hasattr(train_loader, "dataset") else None
    n_val = len(val_loader.dataset) if hasattr(val_loader, "dataset") else None

    # ---------------- Model ----------------
    model = networks.get_model(conf)
    model = nn.DataParallel(model).cuda()

    # ---------------- Optim / Loss ----------------
    criterion, optimizer, scheduler = get_train_setting(model, conf)
    criterion_test = criterion

    if conf.ls:
        criterion = LabelSmoothLoss(0.1)

    if conf.ols:
        criterion = OnlineLabelSmoothing(num_classes=conf.num_class, use_gpu=True)

    # ---------------- RELFG module ----------------
    use_aug_path = ("baseline" not in str(conf.mixmethod))
    feat_dim = 512 if conf.netname in ["resnet18", "resnet34"] else 2048
    if "densenet" in conf.netname:
        feat_dim = {"densenet121": 1024, "densenet161": 2208, "densenet201": 1920}[conf.netname]

    relfg_mod = RELFG_AUG(conf, feat_dim=feat_dim, use_gpu=True) if use_aug_path else RELFG(conf, feat_dim=feat_dim, use_gpu=True)

    # ---------------- Add RELFG-GNN params ----------------
    relfg_params = []
    if getattr(relfg_mod, "relfg_gnn", None) is not None:
        relfg_params += list(relfg_mod.relfg_gnn.parameters())

    if relfg_params:
        optimizer.add_param_group({"params": relfg_params, "lr": conf.lr})

    # ---------------- Train / Validate funcs ----------------
    train, validate = get_proc(conf)

    # ---------------- Banner ----------------
    logging.info(
        "RunSummary | method=RELFG | net=%s | dataset=%s | epochs=%d | batch=%d | "
        "mix=%s | ocl=%s | graph=%s | dist=%s | tau=%.4g | eta=%.4g | "
        "relfg_topk=%s | relfg_layers=%s | relfg_dropout=%s | "
        "trainN=%s | valN=%s | gnn_params=%d",
        conf.netname,
        conf.dataset,
        int(conf.epochs),
        int(conf.batch_size),
        str(conf.mixmethod),
        str(bool(conf.ocl)),
        str(bool(conf.graph)),
        str(conf.distmethod),
        float(conf.tau),
        float(conf.eta),
        str(getattr(conf, "relfg_topk", "NA")),
        str(getattr(conf, "relfg_layers", "NA")),
        str(getattr(conf, "relfg_dropout", "NA")),
        str(n_train),
        str(n_val),
        int(len(relfg_params)),
    )

    # ---------------- Resume ----------------
    if conf.resume:
        ckpt = load_checkpoint(model, conf.resume)
        epoch_start = int(ckpt["epoch"])
        best_score = float(ckpt.get("best_score", best_score))

        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])

        if conf.ocl or conf.graph:
            logging.info("Resume | recomputing RELFG class centers from epoch=%d", epoch_start)
            with torch.no_grad():
                update_relfg_centers(train_loader, model, relfg_mod, conf, epoch_start - 1)
            relfg_mod.update()

        logging.info("ResumeDone | start_epoch=%d | best=%.4f", epoch_start, best_score)

    # ---------------- Eval-only ----------------
    if conf.evaluate:
        logging.info("EvalOnly | start")
        top1, top5, vloss, _, _ = validate(val_loader, model, criterion_test, conf)
        logging.info("EvalOnly | ValLoss=%.6f | Top1=%.4f | Top5=%.4f", float(vloss), float(top1), float(top5))
        print((top1, top5, vloss))
        return

    # ---------------- Main loop ----------------
    wall_t0 = time.time()

    for epoch in range(epoch_start, int(conf.epochs)):
        e_wall_t0 = time.time()
        lr0 = _safe_lr(optimizer, 0, default=conf.lr)
        lr1 = _safe_lr(optimizer, 1, default=conf.lr)

        logging.info(
            "EpochStart | %d/%d | LR=[%.6g, %.6g] | start_relfg=%s",
            epoch + 1,
            int(conf.epochs),
            lr0,
            lr1,
            str(getattr(conf, "start_relfg", getattr(conf, "start_dtrg", 1))),
        )

        # ---- Train ----
        train_t0 = time.time()
        train_loss = train(train_loader, model, criterion, optimizer, relfg_mod, conf, epoch, wmodel=model)
        train_time = time.time() - train_t0

        scheduler.step()

        # ---- Update centers ----
        if conf.ocl or conf.graph:
            relfg_mod.update()

        if conf.ols:
            criterion.update()

        # ---- Eval ----
        eval_t0 = time.time()
        with torch.no_grad():
            conf.cur_epoch = epoch + 1
            top1, top5, val_loss, _, _ = validate(val_loader, model, criterion_test, conf)
        eval_time = time.time() - eval_t0

        # Score = top1 (RELFG-only)
        score = float(top1)
        is_best = score > best_score
        best_score = max(best_score, score)

        # ---- Throughput ----
        if n_train is not None and n_train > 0:
            train_sec_per_img = train_time / float(n_train)
            train_img_per_sec = float(n_train) / train_time if train_time > 0 else 0.0
        else:
            train_sec_per_img = 0.0
            train_img_per_sec = 0.0

        e_time = time.time() - e_wall_t0

        logging.info(
            "EpochEnd | %d/%d | TrainLoss=%.6f | ValLoss=%.6f | "
            "Top1=%.4f | Top5=%.4f | Score=%.4f | Best=%.4f | BestFlag=%s | "
            "Time(train=%s, eval=%s, epoch=%s) | Throughput=%.3f img/s (%.6f s/img)",
            epoch + 1,
            int(conf.epochs),
            float(train_loss),
            float(val_loss),
            float(top1),
            float(top5),
            float(score),
            float(best_score),
            str(bool(is_best)),
            _fmt_hms(train_time),
            _fmt_hms(eval_time),
            _fmt_hms(e_time),
            float(train_img_per_sec),
            float(train_sec_per_img),
        )

        save_checkpoint(
            {
                "epoch": epoch + 1,
                "state_dict": model.module.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_score": best_score,
            },
            is_best,
            outdir=conf["outdir"],
            iteral=conf.iteral,
        )

    total_time = time.time() - wall_t0
    logging.info("RunDone | BestTop1=%.4f | TotalTime=%s", float(best_score), _fmt_hms(total_time))
    print(f"Best Top1: {best_score:.4f} | Total time: {_fmt_hms(total_time)}")


if __name__ == "__main__":
    total_start = time.time()

    conf = get_config()
    set_env(conf)
    set_outdir(conf)
    set_logger(conf)

    main(conf)

    total_time = time.time() - total_start
    print(f"Total runtime: {_fmt_hms(total_time)}")

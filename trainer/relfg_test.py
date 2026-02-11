# trainer/relfg_test.py  (RELFG-only, research-grade)

import os
import time
import numpy as np
import logging
from tqdm import tqdm
from colorama import Fore

import torch

from utils import AverageMeter, accuracy

from sklearn.metrics import (
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)


def _get_outdir(conf):
    outdir = getattr(conf, "outdir", None)
    if outdir is None or str(outdir).strip() == "":
        outdir = "results"
    os.makedirs(outdir, exist_ok=True)
    return outdir


def _should_save_report(conf, epoch_tag: str) -> bool:
    # If user explicitly enables it
    if bool(getattr(conf, "save_report", False)):
        return True

    # Or save every N epochs if provided
    report_every = int(getattr(conf, "report_every", 0) or 0)
    if report_every > 0:
        try:
            e = int(epoch_tag)
            return (e % report_every) == 0
        except Exception:
            return False

    return False


def validate(val_loader, model, criterion, conf):
    batch_time = AverageMeter("Time", ":6.3f")
    losses = AverageMeter("Loss", ":.4e")
    top1m = AverageMeter("Top1", ":6.2f")
    top5m = AverageMeter("Top5", ":6.2f")

    all_preds = []
    all_targets = []

    model.eval()
    end = time.time()

    pbar = tqdm(
        val_loader,
        dynamic_ncols=True,
        total=len(val_loader),
        ascii=True,
        bar_format="{l_bar}%s{bar}%s{r_bar}" % (Fore.GREEN, Fore.RESET),
    )

    with torch.no_grad():
        for inp, target in pbar:
            inp = inp.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)

            out = model(inp)
            # robust output handling
            output = out[0] if isinstance(out, (tuple, list)) else out

            loss = torch.mean(criterion(output, target))
            losses.update(loss.item(), inp.size(0))

            acc1, acc5 = accuracy(output, target, topk=(1, 5))
            top1m.update(acc1.item(), inp.size(0))
            top5m.update(acc5.item(), inp.size(0))

            pred = output.argmax(dim=1)
            all_preds.append(pred.detach().cpu().numpy())
            all_targets.append(target.detach().cpu().numpy())

            batch_time.update(time.time() - end)
            end = time.time()

            pbar.set_postfix(
                batch_time=batch_time.avg,
                loss=losses.avg,
                top1=top1m.avg,
                top5=top5m.avg
            )

    # ---- sklearn metrics ----
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)

    f1_macro = f1_score(y_true, y_pred, average="macro")
    f1_weighted = f1_score(y_true, y_pred, average="weighted")
    bacc = balanced_accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    outdir = _get_outdir(conf)
    epoch_tag = str(getattr(conf, "cur_epoch", "NA"))

    # Always save confusion matrix (small .npy)
    np.save(os.path.join(outdir, f"confusion_matrix_epoch{epoch_tag}.npy"), cm)

    # Save full classification report only if enabled
    if _should_save_report(conf, epoch_tag):
        report = classification_report(y_true, y_pred, digits=4)
        rep_path = os.path.join(outdir, f"classification_report_epoch{epoch_tag}.txt")
        with open(rep_path, "w") as f:
            f.write(report + "\n")
            f.write(f"\nF1_macro: {f1_macro:.6f}\n")
            f.write(f"F1_weighted: {f1_weighted:.6f}\n")
            f.write(f"Balanced_Accuracy: {bacc:.6f}\n")

    # Timing
    total_imgs = int(getattr(top1m, "count", len(y_true)))
    total_time = float(getattr(batch_time, "sum", batch_time.avg * len(val_loader)))
    sec_per_img = total_time / max(1, total_imgs)
    img_per_sec = total_imgs / max(1e-12, total_time)

    logging.info("[VAL] Top1=%.4f Top5=%.4f Loss=%.6f", top1m.avg, top5m.avg, losses.avg)
    logging.info("[VAL] F1_macro=%.4f F1_weighted=%.4f BalancedAcc=%.4f", f1_macro, f1_weighted, bacc)
    logging.info("[VAL] Throughput=%.2f img/s (%.6f s/img)", img_per_sec, sec_per_img)

    # return 5 values (keep main.py unpacking compatible)
    return top1m.avg, top5m.avg, losses.avg, 0.0, 0.0

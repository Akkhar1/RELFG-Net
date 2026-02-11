# trainer/relfg_train.py  (RELFG-only, no midlevel)

import time
import logging
from tqdm import tqdm
from colorama import Fore

import torch

from utils import AverageMeter
from utils import mixmethod as mixops  # snapmix/cutmix/mixup live here


def _get_mixname(conf):
    """
    conf.mixmethod might be:
      - "snapmix"
      - ["snapmix"]
    """
    mm = getattr(conf, "mixmethod", "baseline")
    if isinstance(mm, (list, tuple)):
        mm = mm[0] if len(mm) > 0 else "baseline"
    return str(mm).strip()


def _unpack_model_out(out):
    """
    Robustly extract:
      - logits
      - feature vector xf (fea_pool)
    Works with:
      out = (logits, conv5, mlogits, [fea_pool, pool4_1])
      OR out = logits
    """
    if isinstance(out, (tuple, list)):
        logits = out[0]
        # expected last element holds [fea_pool, ...]
        if len(out) >= 4 and isinstance(out[3], (tuple, list)) and len(out[3]) >= 1:
            xf = out[3][0]
        else:
            raise RuntimeError("Model output format changed: cannot find feature vector xf.")
        return logits, xf
    else:
        raise RuntimeError("Model returned a tensor only; RELFG needs feature vector xf.")


def train(train_loader, model, criterion, optimizer, relfg_mod, conf, epoch, wmodel=None):
    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")
    losses = AverageMeter("Loss", ":.4e")
    relfg_losses = AverageMeter("RELFG", ":.4e")

    # AMP toggle (safe default = False)
    use_amp = bool(getattr(conf, "amp", False))
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    end = time.time()
    model.train()

    if wmodel is None:
        wmodel = model

    mixname = _get_mixname(conf)
    use_aug = ("baseline" not in mixname)

    pbar = tqdm(
        train_loader,
        dynamic_ncols=True,
        total=len(train_loader),
        ascii=True,
        bar_format="{l_bar}%s{bar}%s{r_bar}" % (Fore.BLUE, Fore.RESET),
    )

    # optional: show why relfg_loss may be 0
    start_relfg = int(getattr(conf, "start_relfg", getattr(conf, "start_dtrg", 1)))
    if epoch == 0:
        logging.info("TrainSetup | mix=%s | use_aug=%s | amp=%s | start_relfg=%d",
                     mixname, str(use_aug), str(use_amp), start_relfg)

    for inp, target in pbar:
        data_time.update(time.time() - end)

        inp = inp.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # -------------------- AUG PATH (snapmix/cutmix/mixup) --------------------
        if use_aug:
            mix_fn = getattr(mixops, mixname, None)
            if mix_fn is None:
                raise ValueError(f"Unknown mixmethod: {mixname}")

            inp, ta, tb, lam_a, lam_b = mix_fn(inp, target, conf, wmodel)

            with torch.cuda.amp.autocast(enabled=use_amp):
                output, xf = _unpack_model_out(model(inp))

                loss_a = criterion(output, ta)
                loss_b = criterion(output, tb)
                loss = torch.mean(loss_a * lam_a + loss_b * lam_b)

                if conf.ocl or conf.graph:
                    relfg_loss = relfg_mod(xf, ta, tb, lam_a, lam_b, epoch)
                    relfg_losses.update(relfg_loss.item(), inp.size(0))
                    loss = loss + relfg_loss

        # -------------------- BASELINE PATH --------------------
        else:
            with torch.cuda.amp.autocast(enabled=use_amp):
                output, xf = _unpack_model_out(model(inp))
                loss = torch.mean(criterion(output, target))

                if conf.ocl or conf.graph:
                    relfg_loss = relfg_mod(xf, target, epoch)
                    relfg_losses.update(relfg_loss.item(), inp.size(0))
                    loss = loss + relfg_loss

        # backprop
        losses.update(loss.item(), inp.size(0))

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_time.update(time.time() - end)
        end = time.time()

        pbar.set_postfix(
            batch_time=batch_time.avg,
            data_time=data_time.avg,
            loss=losses.avg,
            relfg_loss=relfg_losses.avg,
        )

    logging.info(
        "TrainEpoch | epoch=%d | loss=%.6f | relfg=%.6f",
        epoch + 1, losses.avg, relfg_losses.avg
    )
    return losses.avg

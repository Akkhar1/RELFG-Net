import time
from tqdm import tqdm
from colorama import Fore

from utils import AverageMeter


def update_relfg(train_loader, model, relfg_mod, conf, epoch):
    """
    Update RELFG class centers when resuming training.

    This runs one pass over the training loader in train() mode
    to accumulate class-wise feature sums/counts inside relfg_mod,
    so that relfg_mod.update() can rebuild centers safely.
    """

    batch_time = AverageMeter("Time", ":6.3f")
    data_time = AverageMeter("Data", ":6.3f")

    end = time.time()
    model.train()

    pbar = tqdm(
        train_loader,
        dynamic_ncols=True,
        total=len(train_loader),
        ascii=True,
        bar_format="{l_bar}%s{bar}%s{r_bar}" % (Fore.BLUE, Fore.RESET),
    )

    for input, target in pbar:
        # data loading time
        data_time.update(time.time() - end)

        input = input.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)

        # model forward: expected output, _, _, [xf, _]
        out = model(input)
        if isinstance(out, (tuple, list)) and len(out) >= 4:
            feats = out[3]
            xf = feats[0]
        else:
            raise RuntimeError("Model output format unexpected. Expected (..., [xf, ...]).")

        # RELFG forward only needs features + target + epoch
        if conf.ocl or conf.graph:
            _ = relfg_mod(xf, target, epoch)

        # batch timing
        batch_time.update(time.time() - end)
        end = time.time()

        pbar.set_postfix(batch_time=batch_time.avg, data_time=data_time.avg)

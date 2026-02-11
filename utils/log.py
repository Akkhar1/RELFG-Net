
import logging
import utils
from utils.conf import print_conf
import os


def set_logger(cfg):
    if 'loglevel' in cfg:
        loglevel = eval('logging.' + cfg.loglevel)
    else:
        loglevel = logging.INFO

    outdir = cfg['outdir']

    if cfg.evaluate:
        log_path = os.path.join(outdir, 'test.log')
    else:
        log_path = os.path.join(outdir, 'train.log')

    logger = logging.getLogger()
    logger.setLevel(loglevel)

    # IMPORTANT: reset handlers (VS Code / SSH safe)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s:%(levelname)s: %(message)s')
    )
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(stream_handler)

    logging.info(print_conf(cfg))
    logging.info(f'Writing logs to file {log_path}')




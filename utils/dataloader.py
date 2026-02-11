from torch.utils import data
import os
import importlib.util


def load_source(module_name: str, file_path: str):
    """Replacement for imp.load_source (Python 3.12+ safe)."""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def get_dataloader(conf):

    src_file = os.path.join('datasets', conf.dataset + '.py')
    dataimp = load_source('loader', src_file)

    ds_train, ds_test = dataimp.get_dataset(conf)

    if 'trainshuffle' in conf:
        trainshuffle = conf.trainshuffle
    else:
        trainshuffle = True

    print('training data:', len(ds_train), 'validation data:', len(ds_test))
    print('train shuffle:', trainshuffle)

    train_loader = data.DataLoader(
        ds_train,
        batch_size=conf.batch_size,
        shuffle=trainshuffle,
        num_workers=conf.workers,
        pin_memory=True
    )

    val_loader = data.DataLoader(
        ds_test,
        batch_size=conf.batch_size,
        shuffle=False,
        num_workers=conf.workers,
        pin_memory=True
    )

    return train_loader, val_loader, ds_train

import os
import importlib.util

def _load_module_from_path(module_name: str, file_path: str):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load spec for module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def get_model(conf):
    if "resnet" in conf.netname:
        net_type = "resnet_ft"
    elif "densenet" in conf.netname:
        net_type = "densenet_ft"
    else:
        raise ValueError(f"{conf.netname} type not supported")

    src_file = os.path.join("networks", net_type + ".py")
    netmod = _load_module_from_path("networks_" + net_type, src_file)
    return netmod.get_net(conf)

def count_params(net):
    print(sum(p.numel() for p in net.parameters() if p.requires_grad))

import torch
import torch.nn as nn
from torchvision import models

class ResNet(nn.Module):
    def __init__(self, conf):
        super().__init__()

        # ---- build backbone (torchvision API-safe) ----
        # Old: models.resnet50(pretrained=conf.pretrained)  (deprecated)
        # New: weights enum or None
        net_fn = getattr(models, conf.netname)

        use_pretrained = bool(conf.pretrained)
        weights = None
        if use_pretrained:
            # best-effort mapping for torchvision resnets
            if conf.netname == "resnet18":
                weights = models.ResNet18_Weights.DEFAULT
            elif conf.netname == "resnet34":
                weights = models.ResNet34_Weights.DEFAULT
            elif conf.netname == "resnet50":
                weights = models.ResNet50_Weights.DEFAULT
            elif conf.netname == "resnet101":
                weights = models.ResNet101_Weights.DEFAULT
            elif conf.netname == "resnet152":
                weights = models.ResNet152_Weights.DEFAULT
            else:
                # fallback: try default if exists
                weights = None

        basenet = net_fn(weights=weights)

        # ---- feature blocks ----
        self.conv3 = nn.Sequential(*list(basenet.children())[:-4])
        self.conv4 = list(basenet.children())[-4]
        self.conv5 = list(basenet.children())[-3]

        # ---- dims ----
        if conf.netname in ["resnet18", "resnet34"]:
            feadim = 512
        elif conf.netname in ["resnet32"]:
            feadim = 64
        else:
            feadim = 2048

        # ---- head ----
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(feadim, conf.num_class)

    def forward(self, x):
        conv3 = self.conv3(x)
        conv4 = self.conv4(conv3)
        conv5 = self.conv5(conv4)

        fea_pool = self.avg_pool(conv5).view(conv5.size(0), -1)
        logits = self.classifier(fea_pool)

        # Keep same tuple structure expected by your training code
        mlogits = None
        pool4_1 = None
        return logits, conv5, mlogits, [fea_pool, pool4_1]

    def get_params(self, param_name):
        ftlayer_params = list(self.conv3.parameters()) + \
                         list(self.conv4.parameters()) + \
                         list(self.conv5.parameters())
        ftlayer_params_ids = list(map(id, ftlayer_params))
        freshlayer_params = filter(lambda p: id(p) not in ftlayer_params_ids, self.parameters())

        return eval(param_name + "_params")

def get_net(conf):
    return ResNet(conf)

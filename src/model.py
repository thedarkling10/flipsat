import torch.nn as nn


def conv_block(c_in, c_out, pool=True):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
              nn.BatchNorm2d(c_out),
              nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(2))
    return layers


class SmallCNN(nn.Module):
    def __init__(self, n_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            *conv_block(3, 16),
            *conv_block(16, 32),
            *conv_block(32, 64),
            *conv_block(64, 128, pool=False),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten())
        self.classifier = nn.Linear(128, n_classes)

    def forward(self, x):
        return self.classifier(self.features(x))

    def stages(self):
        f = self.features
        return [f[0:4], f[4:8], f[8:12], f[12:], self.classifier]


ELIGIBLE = ["features.0.weight", "features.4.weight", "features.8.weight", "features.12.weight", "classifier.weight"]


def eligible_param_names(model) -> list:
    names = [n for n, p in model.named_parameters() if p.ndim >= 2]
    assert names == ELIGIBLE, names
    return names


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    eligible = sum(p.numel() for n, p in model.named_parameters() if p.ndim >= 2)
    return {"total": total, "eligible": eligible}

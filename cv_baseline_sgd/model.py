import torch.nn as nn
import torchvision.models as models

def get_resnet18_for_cifar(num_classes=10):
    model = models.resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(
      in_channels=3,
      out_channels=64,
      kernel_size=3,
      stride=1, padding=1,
      bias=False
    )
    model.maxpool = nn.Identity()
    return model


def get_resnet18_for_food(num_classes=101):
    model = models.resnet18(weights=None, num_classes=num_classes)
    return model
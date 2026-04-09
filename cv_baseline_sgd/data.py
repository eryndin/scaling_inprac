import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from config import BATCH_SIZE, DATA_ROOT



transform_cifar = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])


transform_food = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])




cifar10_train = torchvision.datasets.CIFAR10(
    root=DATA_ROOT, train=True, download=True, transform=transform_cifar)
cifar10_test = torchvision.datasets.CIFAR10(
    root=DATA_ROOT, train=False, download=True, transform=transform_cifar)

cifar100_train = torchvision.datasets.CIFAR100(
    root=DATA_ROOT, train=True, download=True, transform=transform_cifar)
cifar100_test = torchvision.datasets.CIFAR100(
    root=DATA_ROOT, train=False, download=True, transform=transform_cifar)

food101_train = torchvision.datasets.Food101(
    root=DATA_ROOT, split="train", download=True, transform=transform_food)
food101_test = torchvision.datasets.Food101(
    root=DATA_ROOT, split="test", download=True, transform=transform_food)



cifar10_train_loader = DataLoader(cifar10_train, batch_size=BATCH_SIZE, shuffle=True)
cifar10_test_loader = DataLoader(cifar10_test, batch_size=BATCH_SIZE, shuffle=False)

cifar100_train_loader = DataLoader(cifar100_train, batch_size=BATCH_SIZE, shuffle=True)
cifar100_test_loader = DataLoader(cifar100_test, batch_size=BATCH_SIZE, shuffle=False)

food101_train_loader = DataLoader(food101_train, batch_size=BATCH_SIZE, shuffle=True)
food101_test_loader = DataLoader(food101_test, batch_size=BATCH_SIZE, shuffle=False)



print(f"\nCIFAR10:  {len(cifar10_train)} train / {len(cifar10_test)} test")
print(f"CIFAR100: {len(cifar100_train)} train / {len(cifar100_test)} test")
print(f"Food101:  {len(food101_train)} train / {len(food101_test)} test")
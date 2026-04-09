import os
os.environ['CUDA_VISIBLE_DEVICES'] = '3' 


import torch

from config import NUM_EPOCHS
from data import (
    cifar10_train_loader, cifar10_test_loader,
    cifar100_train_loader, cifar100_test_loader,
    food101_train_loader, food101_test_loader
)
from model import get_resnet18_for_cifar, get_resnet18_for_food
from train import train_model, accuracy
from visualize import plot_training_results


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")



# ========== CIFAR10 ==========
model_cifar10 = get_resnet18_for_cifar(num_classes=10).to(device)

print('\nTraining CIFAR10')
cifar10_losses, cifar10_accuracies = train_model(
  model_cifar10, cifar10_train_loader, cifar10_test_loader,
  num_epochs=NUM_EPOCHS[0], device=device
)



# ========== CIFAR100 ==========
model_cifar100 = get_resnet18_for_cifar(num_classes=100).to(device)

print('\nTraining CIFAR100')
cifar100_losses, cifar100_accuracies = train_model(
  model_cifar100, cifar100_train_loader, cifar100_test_loader,
  num_epochs=NUM_EPOCHS[1], device=device
)



# ========== Food101 ==========
model_food101 = get_resnet18_for_food(num_classes=101).to(device)

print('\nTraining FOOD101')
food101_losses, food101_accuracies = train_model(
  model_food101, food101_train_loader, food101_test_loader,
  num_epochs=NUM_EPOCHS[2], device=device
)



# ========== Визуализация ==========

plot_training_results(
    losses_list=[cifar10_losses, cifar100_losses, food101_losses],
    accuracies_list=[cifar10_accuracies, cifar100_accuracies, food101_accuracies],
    save_name='test1.png'
)

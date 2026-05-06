import torch
from config import NUM_EPOCHS
from data import (
    cifar10_train_loader,  cifar10_test_loader,
    cifar100_train_loader, cifar100_test_loader,
    food101_train_loader,  food101_test_loader,
)
from model import get_resnet18_for_cifar, get_resnet18_for_food
from train import train_model
from visualize import plot_training_results



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Устройство: {device}")


# ========== CIFAR10 ==========
model_cifar10 = get_resnet18_for_cifar(num_classes=10).to(device)
print('\nTraining CIFAR10')
cifar10_history = train_model(
    model_cifar10, cifar10_train_loader, cifar10_test_loader,
    num_epochs=NUM_EPOCHS[0], device=device,
)


# ========== CIFAR100 ==========
model_cifar100 = get_resnet18_for_cifar(num_classes=100).to(device)
print('\nTraining CIFAR100')
cifar100_history = train_model(
    model_cifar100, cifar100_train_loader, cifar100_test_loader,
    num_epochs=NUM_EPOCHS[1], device=device,
)


# ========== Food101 ==========
model_food101 = get_resnet18_for_food(num_classes=101).to(device)
print('\nTraining Food101')
food101_history = train_model(
    model_food101, food101_train_loader, food101_test_loader,
    num_epochs=NUM_EPOCHS[2], device=device,
)


# ========== Визуализация ==========
histories = [
    {'label': 'CIFAR10',  'color': 'green',  **cifar10_history},
    {'label': 'CIFAR100', 'color': 'blue',   **cifar100_history},
    {'label': 'Food101',  'color': 'red',    **food101_history},
]

plot_training_results(histories, save_name='sgd_momentum+aug+scheduler')
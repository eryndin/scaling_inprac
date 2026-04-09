import time
import torch
import torch.nn as nn
import torch.optim as optim

from config import LEARNING_RATE

def train_one_epoch(model, train_loader, criterion, optimizer, device):
  model.train()
  total_loss = 0.0
  num_batches = 0

  for images, labels in train_loader:
      images = images.to(device)
      labels = labels.to(device)

      outputs = model(images)
      loss = criterion(outputs, labels)

      optimizer.zero_grad()
      loss.backward()
      optimizer.step()

      total_loss += loss.item()
      num_batches += 1

  return total_loss / num_batches



def accuracy(model, test_loader, device):
  model.eval()
  correct = 0
  total = 0

  with torch.no_grad():
    for images, labels in test_loader:
      images = images.to(device)
      labels = labels.to(device)

      outputs = model(images)
      _, predicted = torch.max(outputs, dim=1)

      total += labels.size(0)
      correct += (predicted == labels).sum().item()

  return correct / total



def train_model(model, train_loader, test_loader, num_epochs, device):
  criterion = nn.CrossEntropyLoss()
  optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE)

  train_losses = []
  test_accuracies = []

  for epoch in range(num_epochs):
    start_time = time.time()

    train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
    test_accuracy = accuracy(model, test_loader, device)

    train_losses.append(train_loss)
    test_accuracies.append(test_accuracy)

    epoch_time = time.time() - start_time

    print('=' * 80)
    print(f"  Эпоха [{epoch + 1}/{num_epochs}]  |  "
          f"Loss: {train_loss:.4f}  |  "
          f"Accuracy: {test_accuracy:.2f}  |  "
          f"Время: {epoch_time:.1f} сек")
    print('=' * 80)

  return train_losses, test_accuracies
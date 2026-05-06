import time
import torch
import torch.nn as nn
import torch.optim as optim

from config import LEARNING_RATE

def run_epoch(model, loader, criterion, optimizer, device, training: bool):
    model.train() if training else model.eval()
 
    total_loss = 0.0
    correct = 0
    total = 0
 
    ctx = torch.enable_grad() if training else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
 
            outputs = model(images)
            loss = criterion(outputs, labels)
 
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
 
            total_loss += loss.item()
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
 
    avg_loss = total_loss / len(loader)
    acc = correct / total
    return avg_loss, acc
 
 
def train_model(model, train_loader, test_loader, num_epochs, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
 
    history = {
        'train_loss': [],
        'train_accuracy': [],
        'test_loss': [],
        'test_accuracy': [],
        'lr' : []
    }
 
    for epoch in range(num_epochs):
        start_time = time.time()
 
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer, device, training=True)
        test_loss, test_acc = run_epoch(
            model, test_loader, criterion, optimizer, device, training=False)

        scheduler.step()
 
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(train_loss)
        history['train_accuracy'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_accuracy'].append(test_acc)
        history['lr'].append(current_lr)

        epoch_time = time.time() - start_time
        print('=' * 130)
        print(f"  Эпоха [{epoch+1}/{num_epochs}]  |  "
              f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  |  "
              f"Test Loss: {test_loss:.4f}  Test Acc: {test_acc:.4f}  |  "
              f"LR: {current_lr:.6f}  |  Время: {epoch_time:.1f} сек")
        print('=' * 130)
 
    return history
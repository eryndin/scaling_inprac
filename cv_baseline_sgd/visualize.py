import matplotlib.pyplot as plt
from config import NUM_EPOCHS, RESULT_ROOT

def plot_training_results(losses_list, accuracies_list, save_name='curves.png'):
  fig, ax = plt.subplots(3, 2, figsize=(15, 15))

  colors = ['green', 'blue', 'red']
  labels = ['CIFAR10', 'CIFAR100', 'Food101']

  for i, (losses, accuracies, label, epochs, color) in enumerate(zip(
      losses_list,
      accuracies_list,
      labels,
      NUM_EPOCHS,
      colors
  )):
    if not losses:
      continue
    
    grid = range(1, len(losses) + 1)
    ax[i][0].plot(grid, losses, marker="o", label=label, color=color)
    ax[i][0].set_title("Training Loss")
    ax[i][0].set_xlabel("Epoch")
    ax[i][0].set_ylabel("Loss")
    ax[i][0].legend()
    ax[i][0].grid(True)

    ax[i][1].plot(grid, accuracies, marker="o", label=label, color=color)
    ax[i][1].set_title("Accuracy")
    ax[i][1].set_xlabel("Epoch")
    ax[i][1].set_ylabel("Accuracy (%)")
    ax[i][1].legend()
    ax[i][1].grid(True)

  plt.tight_layout()
  plt.savefig(RESULT_ROOT + save_name, dpi=150, bbox_inches='tight')
  print(f"График сохранён как {save_name}")

  
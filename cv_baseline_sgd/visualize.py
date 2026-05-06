import matplotlib.pyplot as plt
from config import RESULT_ROOT


def plot_training_results(histories: list[dict], save_name: str = 'result'):
    for entry in histories:
        label = entry['label']
        color = entry['color']

        train_loss = entry['train_loss']
        test_loss = entry['test_loss']
        train_acc = entry['train_accuracy']
        test_acc = entry['test_accuracy']

        if not train_loss:
            continue

        epochs = range(1, len(train_loss) + 1)

        fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(label + ' ' + save_name, fontsize=15, fontweight='bold')


        ax_loss.plot(epochs, train_loss, label='Train Loss', color='blue')
        ax_loss.plot(epochs, test_loss, label='Test Loss',  color='orange')
        ax_loss.set_title('Loss')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss')
        ax_loss.set_yscale('log')
        ax_loss.legend()


        ax_acc.plot(epochs, train_acc, label='Train Accuracy', color='blue')
        ax_acc.plot(epochs, test_acc, label='Test Accuracy',  color='orange')
        ax_acc.set_title('Accuracy')
        ax_acc.set_xlabel('Epoch')
        ax_acc.set_ylabel('Accuracy')
        ax_acc.legend()


        plt.tight_layout()
        filename = f"{RESULT_ROOT}{label.lower()}_{save_name}.png"
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"График сохранён: {filename}")
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os
import copy
import matplotlib.pyplot as plt

# ================= Configuration Parameters =================
DATA_DIR = '/home/liweifeng/PycharmProjects/Datasets/RSDD_stage/4/'  # Root directory of your dataset, must contain 'train' and 'test' folders
BATCH_SIZE = 8  # Batch size
NUM_EPOCHS = 200  # Number of training epochs
LEARNING_RATE = 0.001  # Learning rate
NUM_CLASSES = 2  # Number of classes
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # Automatically detect GPU


def main():
    print(f"Using device: {DEVICE}")

    # ================= 1. Data Preprocessing and Loading =================
    # Define data transformations and preprocessing
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((64, 64)),  # Resize images to match most pretrained models
            # transforms.RandomHorizontalFlip(),  # Random horizontal flip (Data Augmentation)
            transforms.ToTensor(),  # Convert to Tensor
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])  # Normalize
        ]),
        'test': transforms.Compose([
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Load datasets
    image_datasets = {x: datasets.ImageFolder(os.path.join(DATA_DIR, x), data_transforms[x])
                      for x in ['train', 'test']}

    # Create DataLoaders
    dataloaders = {x: DataLoader(image_datasets[x], batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
                   for x in ['train', 'test']}

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'test']}
    class_names = image_datasets['train'].classes

    print(f"Detected classes: {class_names}")
    print(f"Training samples: {dataset_sizes['train']}, Testing samples: {dataset_sizes['test']}")

    # ================= 2. Model Definition =================
    # Use pretrained ResNet18 model (Transfer Learning)
    model = models.resnet18(pretrained=True)

    # Modify the last fully connected layer to match your number of classes (5 classes)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, NUM_CLASSES)

    model = model.to(DEVICE)

    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # ================= 3. Training Loop =================
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    # Dictionary to save history for plotting
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}

    print("\nStart training...")
    for epoch in range(NUM_EPOCHS):
        print(f'Epoch {epoch + 1}/{NUM_EPOCHS}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'test']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()  # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(DEVICE)
                labels = labels.to(DEVICE)

                # Zero the parameter gradients
                optimizer.zero_grad()

                # Forward pass
                # Track history if only in train
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward pass + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # Save history
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['test_loss'].append(epoch_loss)
                history['test_acc'].append(epoch_acc.item())

            # Deep copy the model if it has the best accuracy so far
            if phase == 'test' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), 'models/best_model_RSDD_stage_4.pth')  # Save the best model weights
                print(" -> Best model found, saved.")

        print()

    print(f'Training complete. Best validation Acc: {best_acc:4f}')

    # ================= 4. Visualization =================
    plot_training_history(history)


def plot_training_history(history):
    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(12, 5))

    # Plot Loss
    plt.subplot(1, 2, 1)
    plt.plot(epochs, history['train_loss'], 'b-', label='Training Loss')
    plt.plot(epochs, history['test_loss'], 'r-', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # Plot Accuracy
    plt.subplot(1, 2, 2)
    plt.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy')
    plt.plot(epochs, history['test_acc'], 'r-', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_result_RSDD_stage_4.png')  # Save the training plot
    plt.show()


if __name__ == '__main__':
    main()

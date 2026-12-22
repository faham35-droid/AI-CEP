import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import ResNet18_Weights, ResNet50_Weights
from model import CNNSteelDefect, get_transfer_model
from utils import compute_entropy
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import numpy as np

# -------------------------
# Configuration
# -------------------------
DATA_DIR = r'D:\AI-CEP\NEU_surface_defect'  # Update this path
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 1e-4
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_SAVE_PATH = 'best_steel_defect_model.pth'

# Classes: the NEU surface defect dataset has 6 defect types + normal
# Typical names: 'SCRATCH', 'DENT', 'INCLUSION', 'PIT', 'ROLLOVER', 'MINOR', 'NORMAL'
# We'll assume the folder structure includes subfolders for each class.
CLASS_NAMES = ['NORMAL', 'SCRATCH', 'DENT', 'INCLUSION', 'PIT', 'ROLLOVER', 'MINOR']
NUM_CLASSES = len(CLASS_NAMES)  # 7 if including normal; adjust if dataset has 6 defects only.

# -------------------------
# Data Loaders
# -------------------------
def get_dataloaders(data_dir, batch_size=32):
    """
    Expected directory structure:
    data_dir/
        train/
            NORMAL/
            SCRATCH/
            ...
        val/
            NORMAL/
            ...
    Returns train_loader, val_loader, class_to_idx
    """
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }

    dataloaders = {
        x: DataLoader(image_datasets[x], batch_size=batch_size, shuffle=True, num_workers=4)
        for x in ['train', 'val']
    }

    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes

    return dataloaders, dataset_sizes, class_names

# -------------------------
# Training Loop
# -------------------------
def train_model(model, dataloaders, dataset_sizes, num_epochs=10, lr=1e-4, device=DEVICE):
    since = time.time()
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters() if hasattr(model, 'fc') else model.parameters(), lr=lr)

    best_model_wts = model.state_dict()
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch+1}/{num_epochs}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # Zero parameter gradients
                optimizer.zero_grad()

                # Forward
                with torch.set_grad_enabled(phase):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                # Backward + optimize only if in training phase
                if phase == 'train':
                    loss.backward()
                    optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # Deep copy the model if it's the best so far
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = model.state_dict()

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model

# -------------------------
# Evaluation
# -------------------------
def evaluate_model(model, dataloaders, dataset_sizes, class_names, device=DEVICE):
    model = model.to(device)
    model.eval()
    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in dataloaders['val']:
            inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds)
    print(f'Validation Accuracy: {accuracy:.4f}')

    print('Classification Report:')
    print(classification_report(all_labels, all_preds, target_names=class_names))

    print('Confusion Matrix:')
    print(confusion_matrix(all_labels, all_preds))

    # Per-sample entropy
    entropies = np.array([compute_entropy(p) for p in all_probs])
    print('Sample Entropies (first 10):', entropies[:10])

    return all_preds, all_labels, all_probs, entropies

# -------------------------
# Main
# -------------------------
if __name__ == '__main__':
    import time
    # Update DATA_DIR to point to the NEU surface defect dataset
    if not os.path.isdir(DATA_DIR):
        print(f'DATA_DIR {DATA_DIR} not found. Please update the path to the NEU dataset.')
    else:
        dataloaders, dataset_sizes, class_names = get_dataloaders(DATA_DIR, batch_size=BATCH_SIZE)
        # Choose transfer model
        model = get_transfer_model(model_name='resnet18', num_classes=NUM_CLASSES, pretrained=True)
        model = train_model(model, dataloaders, dataset_sizes, num_epochs=NUM_EPOCHS, lr=LEARNING_RATE, device=DEVICE)
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f'Model saved to {MODEL_SAVE_PATH}')

        # Evaluate
        print('\n=== Evaluation ===')
        evaluate_model(model, dataloaders, dataset_sizes, class_names, device=DEVICE)
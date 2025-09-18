import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import timm
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from PIL import Image
import requests
import zipfile
import os
import tempfile
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
from glob import glob
import io
import random
import pickle
import json
from datetime import datetime
import optuna
from optuna.integration import PyTorchLightningPruningCallback
import warnings

warnings.filterwarnings('ignore')


class PlayingCardDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.data = ImageFolder(data_dir, transform=transform)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

    @property
    def classes(self):
        return self.data.classes


class SimpleCardClassifier(nn.Module):
    def __init__(self, num_classes=53, model_name='efficientnet_b0', dropout=0.2):
        super().__init__()
        self.model_name = model_name
        self.base_model = timm.create_model(model_name, pretrained=True)

        # Get feature size based on model
        if 'efficientnet' in model_name:
            feature_size = self.base_model.classifier.in_features
            self.base_model.classifier = nn.Identity()
        elif 'resnet' in model_name:
            feature_size = self.base_model.fc.in_features
            self.base_model.fc = nn.Identity()
        elif 'mobilenet' in model_name:
            feature_size = self.base_model.classifier.in_features
            self.base_model.classifier = nn.Identity()
        elif 'vit' in model_name:
            feature_size = self.base_model.head.in_features
            self.base_model.head = nn.Identity()
        else:
            feature_size = 1280  # Default fallback

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feature_size, num_classes)
        )

    def forward(self, x):
        features = self.base_model(x)
        if len(features.shape) > 2:
            features = torch.flatten(features, 1)
        return self.classifier(features)


def get_smart_augmentation_transforms(dataset_size_per_class, image_size=(224, 224)):
    """Create smart augmentation based on dataset size"""
    base_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Auto-enable augmentation if small dataset
    if dataset_size_per_class < 100:
        train_transform = transforms.Compose([
            transforms.Resize((int(image_size[0] * 1.1), int(image_size[1] * 1.1))),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        return train_transform, base_transform, True
    else:
        return base_transform, base_transform, False


def create_optimizer(model, optimizer_name, lr, weight_decay):
    """Create optimizer based on name"""
    if optimizer_name == 'Adam':
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'AdamW':
        return optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == 'SGD':
        return optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=0.9)
    else:
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)


def objective(trial, train_loader, val_loader, device, num_classes, num_epochs=15):
    """Optuna objective function for hyperparameter optimization"""

    # Suggest hyperparameters
    model_name = trial.suggest_categorical('model', ['efficientnet_b0', 'resnet18', 'mobilenetv3_small_100'])
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    optimizer_name = trial.suggest_categorical('optimizer', ['Adam', 'AdamW', 'SGD'])
    weight_decay = trial.suggest_float('weight_decay', 1e-6, 1e-2, log=True)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)

    # Recreate data loaders with new batch size
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Create model
    model = SimpleCardClassifier(num_classes=num_classes, model_name=model_name, dropout=dropout)
    model.to(device)

    # Create optimizer and criterion
    optimizer = create_optimizer(model, optimizer_name, lr, weight_decay)
    criterion = nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(num_epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

        # Validation
        model.eval()
        correct = 0
        total = 0
        val_loss = 0
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                val_loss += criterion(output, target).item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)

        accuracy = correct / total

        # Report to Optuna
        trial.report(accuracy, epoch)

        # Prune if not promising
        if trial.should_prune():
            raise optuna.TrialPruned()

    return accuracy


class AutoMLPipeline:
    def __init__(self, device):
        self.device = device
        self.best_params = None
        self.study = None

    def auto_optimize(self, train_loader, val_loader, num_classes, n_trials=50, progress_callback=None):
        """Run automated hyperparameter optimization"""

        study = optuna.create_study(
            direction='maximize',
            pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=5)
        )

        def objective_wrapper(trial):
            try:
                return objective(trial, train_loader, val_loader, self.device, num_classes, num_epochs=15)
            except Exception as e:
                return 0.0  # Return poor score for failed trials

        study.optimize(objective_wrapper, n_trials=n_trials,
                       callbacks=[progress_callback] if progress_callback else None)

        self.study = study
        self.best_params = study.best_params

        return study.best_params, study.best_value

    def create_optimized_model(self, num_classes):
        """Create model with best parameters"""
        if self.best_params is None:
            raise ValueError("Must run optimization first")

        model = SimpleCardClassifier(
            num_classes=num_classes,
            model_name=self.best_params['model'],
            dropout=self.best_params['dropout']
        )
        return model

    def get_optimization_results(self):
        """Get detailed optimization results"""
        if self.study is None:
            return None

        df = self.study.trials_dataframe()
        return df


@st.cache_data
def download_dataset_from_drive_folder(folder_id, extract_path):
    """Download dataset from Google Drive folder using gdown"""
    try:
        import gdown
        os.makedirs(extract_path, exist_ok=True)
        folder_url = f"https://drive.google.com/drive/folders/{folder_id}"
        gdown.download_folder(folder_url, output=extract_path, quiet=False, use_cookies=False)
        return True
    except Exception as e:
        st.error(f"Error downloading dataset: {str(e)}")
        st.error("Please ensure the folder is publicly accessible and try installing gdown: pip install gdown")
        return False


def extract_file_id_from_url(url):
    """Extract file ID from Google Drive URL"""
    if "/file/d/" in url:
        return url.split("/file/d/")[1].split("/")[0]
    elif "/folders/" in url:
        return url.split("/folders/")[1].split("/")[0]
    else:
        return url


@st.cache_data
def download_and_extract_dataset(url_or_id, extract_path, is_folder=False):
    """Download and extract dataset from Google Drive"""
    try:
        import gdown
        import zipfile

        os.makedirs(extract_path, exist_ok=True)

        if is_folder:
            folder_id = extract_file_id_from_url(url_or_id)
            return download_dataset_from_drive_folder(folder_id, extract_path)
        else:
            file_id = extract_file_id_from_url(url_or_id)
            file_url = f"https://drive.google.com/uc?id={file_id}"

            st.info(f"Downloading from: {file_url}")

            zip_path = os.path.join(extract_path, "dataset.zip")
            gdown.download(file_url, zip_path, quiet=False)

            if not os.path.exists(zip_path):
                st.error("Failed to download file. Please check the URL and permissions.")
                return False

            st.info(f"Downloaded {os.path.getsize(zip_path) / 1024 / 1024:.1f} MB")

            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_path)

            os.remove(zip_path)
            return True
    except ImportError:
        st.error("gdown package is required but not installed. Please install it with: pip install gdown")
        return False
    except Exception as e:
        st.error(f"Error downloading dataset: {str(e)}")
        return False


@st.cache_data
def download_model_from_drive(url_or_id):
    """Download trained model from Google Drive"""
    try:
        import gdown

        file_id = extract_file_id_from_url(url_or_id)
        file_url = f"https://drive.google.com/uc?id={file_id}"

        st.info(f"Downloading model from: {file_url}")

        # Create temporary file
        temp_dir = tempfile.mkdtemp()
        model_path = os.path.join(temp_dir, "model.pth")

        gdown.download(file_url, model_path, quiet=False)

        if not os.path.exists(model_path):
            st.error("Failed to download model file. Please check the URL and permissions.")
            return None

        st.info(f"Downloaded {os.path.getsize(model_path) / 1024 / 1024:.1f} MB")

        # Load the model
        model_package = torch.load(model_path, map_location='cpu', weights_only=False)

        # Clean up temporary file
        os.remove(model_path)
        os.rmdir(temp_dir)

        return model_package

    except ImportError:
        st.error("gdown package is required but not installed. Please install it with: pip install gdown")
        return None
    except Exception as e:
        st.error(f"Error downloading model: {str(e)}")
        return None


def analyze_dataset(data_dir):
    """Analyze dataset properties"""
    analysis = {
        'classes': [],
        'samples_per_class': {},
        'total_samples': 0,
        'avg_samples_per_class': 0,
        'min_samples_per_class': float('inf'),
        'max_samples_per_class': 0
    }

    for class_dir in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_dir)
        if os.path.isdir(class_path):
            images = [f for f in os.listdir(class_path) if
                      f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]
            num_images = len(images)

            analysis['classes'].append(class_dir)
            analysis['samples_per_class'][class_dir] = num_images
            analysis['total_samples'] += num_images
            analysis['min_samples_per_class'] = min(analysis['min_samples_per_class'], num_images)
            analysis['max_samples_per_class'] = max(analysis['max_samples_per_class'], num_images)

    if len(analysis['classes']) > 0:
        analysis['avg_samples_per_class'] = analysis['total_samples'] / len(analysis['classes'])

    return analysis


def save_model_and_metadata(model, class_names, train_losses, val_losses, train_accuracies, val_accuracies,
                            transform_params, best_params=None, optimization_results=None):
    """Save model state dict, class names, and training history"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    model_package = {
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'num_classes': len(class_names),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
        'transform_params': transform_params,
        'timestamp': timestamp,
        'final_train_acc': train_accuracies[-1] if train_accuracies else 0,
        'final_val_acc': val_accuracies[-1] if val_accuracies else 0,
        'model_architecture': getattr(model, 'model_name', 'SimpleCardClassifier'),
        'best_hyperparameters': best_params,
        'optimization_results': optimization_results
    }

    return model_package


def load_model_from_package(model_package, device):
    """Load model from saved package"""
    num_classes = model_package['num_classes']
    model_name = model_package.get('model_architecture', 'efficientnet_b0')

    # Handle old models
    if 'best_hyperparameters' in model_package and model_package['best_hyperparameters']:
        params = model_package['best_hyperparameters']
        model = SimpleCardClassifier(
            num_classes=num_classes,
            model_name=params.get('model', model_name),
            dropout=params.get('dropout', 0.2)
        )
    else:
        model = SimpleCardClassifier(num_classes=num_classes, model_name=model_name)

    model.load_state_dict(model_package['model_state_dict'])
    model.to(device)
    return model


def calculate_accuracy(model, dataloader, device):
    """Calculate accuracy on a dataset"""
    model.eval()
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    return accuracy, all_preds, all_labels


def train_model_manual(train_loader, val_loader, num_epochs, device, learning_rate=0.001, optimizer_type='Adam',
                       model_architecture='efficientnet_b0', weight_decay=1e-4):
    """Manual training with user-selected parameters"""
    num_classes = len(train_loader.dataset.classes)
    model = SimpleCardClassifier(num_classes=num_classes, model_name=model_architecture)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = create_optimizer(model, optimizer_type, learning_rate, weight_decay)

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    progress_bar = st.progress(0)
    status_text = st.empty()

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = 100 * correct_train / total_train
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # Validation phase
        val_acc, _, _ = calculate_accuracy(model, val_loader, device)
        val_accuracies.append(val_acc)

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * labels.size(0)

        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        progress_bar.progress((epoch + 1) / num_epochs)
        status_text.text(
            f"Epoch {epoch + 1}/{num_epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

    return model, train_losses, val_losses, train_accuracies, val_accuracies


def train_with_automl(train_loader, val_loader, device, n_trials=50):
    """AutoML training pipeline"""
    num_classes = len(train_loader.dataset.classes)

    # Initialize AutoML pipeline
    automl = AutoMLPipeline(device)

    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()

    def progress_callback(study, trial):
        progress = trial.number / n_trials
        progress_bar.progress(progress)
        status_text.text(f"Trial {trial.number + 1}/{n_trials} - Best accuracy: {study.best_value:.4f}")

    # Run optimization
    st.info("Running hyperparameter optimization...")
    best_params, best_score = automl.auto_optimize(
        train_loader, val_loader, num_classes, n_trials=n_trials, progress_callback=progress_callback
    )

    st.success(f"Optimization complete - Best validation accuracy: {best_score:.4f}")

    # Train final model with best parameters
    st.info("Training final model with best parameters...")

    # Create optimized model
    model = automl.create_optimized_model(num_classes)
    model.to(device)

    # Create optimizer with best parameters
    optimizer = create_optimizer(
        model, best_params['optimizer'], best_params['lr'], best_params['weight_decay']
    )
    criterion = nn.CrossEntropyLoss()

    # Recreate data loaders with best batch size
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset
    train_loader = DataLoader(train_dataset, batch_size=best_params['batch_size'], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=best_params['batch_size'], shuffle=False, num_workers=0)

    # Training loop for final model
    num_epochs = 25  # More epochs for final training
    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = 100 * correct_train / total_train
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        # Validation phase
        val_acc, _, _ = calculate_accuracy(model, val_loader, device)
        val_accuracies.append(val_acc)

        model.eval()
        running_loss = 0.0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                running_loss += loss.item() * labels.size(0)

        val_loss = running_loss / len(val_loader.dataset)
        val_losses.append(val_loss)

        progress_bar.progress((epoch + 1) / num_epochs)
        status_text.text(
            f"Final Training - Epoch {epoch + 1}/{num_epochs} - Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")

    optimization_results = automl.get_optimization_results()

    return model, train_losses, val_losses, train_accuracies, val_accuracies, best_params, optimization_results


def preprocess_image(image, transform):
    """Preprocess uploaded image for prediction"""
    return transform(image).unsqueeze(0)


def preprocess_image_from_path(image_path, transform):
    """Preprocess image from file path for prediction"""
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0)
    return image, image_tensor


def predict(model, image_tensor, device):
    """Make prediction on preprocessed image"""
    model.eval()
    with torch.no_grad():
        image_tensor = image_tensor.to(device)
        outputs = model(image_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
    return probabilities.cpu().numpy().flatten()


def get_random_test_images(test_folder, num_images=10):
    """Get random test images from the test folder"""
    test_images = glob(os.path.join(test_folder, "*", "*"))
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif')
    test_images = [img for img in test_images if img.lower().endswith(image_extensions)]

    if len(test_images) < num_images:
        st.warning(f"Only {len(test_images)} images found in test folder. Showing all available images.")
        return test_images

    return random.sample(test_images, num_images)


def visualize_predictions(image, probabilities, class_names, image_path=None):
    """Visualize image with predictions"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Display image
    ax1.imshow(image)
    ax1.axis('off')
    if image_path:
        true_class = os.path.basename(os.path.dirname(image_path))
        ax1.set_title(f'True Class: {true_class}', fontsize=12)
    else:
        ax1.set_title('Test Image', fontsize=12)

    # Display top 5 predictions
    top5_indices = np.argsort(probabilities)[-5:][::-1]
    top5_probs = probabilities[top5_indices]
    top5_classes = [class_names[i] for i in top5_indices]

    colors = ['green' if i == 0 else 'blue' for i in range(5)]
    bars = ax2.barh(range(5), top5_probs, color=colors)
    ax2.set_yticks(range(5))
    ax2.set_yticklabels(top5_classes)
    ax2.set_xlabel('Probability')
    ax2.set_title('Top 5 Predictions')
    ax2.set_xlim(0, 1)

    for i, (bar, prob) in enumerate(zip(bars, top5_probs)):
        ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{prob:.3f}', va='center', fontsize=10)

    plt.tight_layout()
    return fig


def plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(train_losses, label='Training Loss', color='blue')
    ax1.plot(val_losses, label='Validation Loss', color='red')
    ax1.set_title('Model Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(train_accuracies, label='Training Accuracy', color='blue')
    ax2.plot(val_accuracies, label='Validation Accuracy', color='red')
    ax2.set_title('Model Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    return fig


def plot_hyperparameter_optimization(optimization_results):
    """Plot hyperparameter optimization results with scatter plot for progress"""
    if optimization_results is None or optimization_results.empty:
        return None

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # Trial progression - using scatter plot with integer x-axis
    trial_numbers = optimization_results['number'].values
    accuracies = optimization_results['value'].values
    axes[0, 0].scatter(trial_numbers, accuracies, alpha=0.7, s=30)
    axes[0, 0].set_title('Optimization Progress (Trial vs Accuracy)')
    axes[0, 0].set_xlabel('Trial Number')
    axes[0, 0].set_ylabel('Validation Accuracy')
    axes[0, 0].grid(True, alpha=0.3)
    # Force integer ticks on x-axis
    axes[0, 0].set_xticks(np.arange(0, max(trial_numbers) + 1, max(1, len(trial_numbers) // 10)))

    # Parameter importance (if available)
    if 'params_lr' in optimization_results.columns:
        axes[0, 1].scatter(optimization_results['params_lr'], optimization_results['value'], alpha=0.6)
        axes[0, 1].set_title('Learning Rate vs Accuracy')
        axes[0, 1].set_xlabel('Learning Rate')
        axes[0, 1].set_ylabel('Validation Accuracy')
        axes[0, 1].set_xscale('log')
        axes[0, 1].grid(True)

    # Model performance by architecture
    if 'params_model' in optimization_results.columns:
        model_perf = optimization_results.groupby('params_model')['value'].mean().sort_values(ascending=False)
        axes[1, 0].bar(model_perf.index, model_perf.values)
        axes[1, 0].set_title('Model Architecture Performance')
        axes[1, 0].set_xlabel('Architecture')
        axes[1, 0].set_ylabel('Average Validation Accuracy')
        axes[1, 0].tick_params(axis='x', rotation=45)
        axes[1, 0].grid(True)

    # Optimizer performance
    if 'params_optimizer' in optimization_results.columns:
        opt_perf = optimization_results.groupby('params_optimizer')['value'].mean().sort_values(ascending=False)
        axes[1, 1].bar(opt_perf.index, opt_perf.values)
        axes[1, 1].set_title('Optimizer Performance')
        axes[1, 1].set_xlabel('Optimizer')
        axes[1, 1].set_ylabel('Average Validation Accuracy')
        axes[1, 1].grid(True)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    return fig


def main():
    st.set_page_config(
        page_title="Card Classifier",
        page_icon="🃏",
        layout="wide"
    )

    st.title("Card Classifier Neural Network")
    st.markdown("---")

    # Sidebar for configuration
    st.sidebar.header("Configuration")

    # Model Mode Selection
    st.sidebar.subheader("Model Mode")
    model_mode = st.sidebar.selectbox(
        "Choose Model Mode",
        ["Train New Model", "Load Saved Model"],
    )

    # Model upload section for saved models
    if model_mode == "Load Saved Model":
        st.sidebar.subheader("Upload or Download Trained Model")

        # Choose between upload or download
        model_source = st.sidebar.radio(
            "Model Source",
            ["Upload from Computer", "Download from Google Drive"],
        )

        if model_source == "Upload from Computer":
            uploaded_model = st.sidebar.file_uploader(
                "Upload your trained model (.pth file)",
                type=['pth'],
                help="Upload a previously trained model file"
            )

            if uploaded_model is not None:
                try:
                    model_package = torch.load(uploaded_model, map_location='cpu', weights_only=False)

                    st.sidebar.success("Model loaded successfully")
                    st.sidebar.write(f"**Model Info:**")
                    st.sidebar.write(f"- Classes: {model_package['num_classes']}")
                    st.sidebar.write(
                        f"- Architecture: {model_package.get('model_architecture', 'SimpleCardClassifier')}")
                    st.sidebar.write(f"- Trained: {model_package.get('timestamp', 'Unknown')}")
                    if 'final_val_acc' in model_package:
                        st.sidebar.write(f"- Final Val Acc: {model_package['final_val_acc']:.2f}%")

                    # Show if it was trained with AutoML
                    if 'best_hyperparameters' in model_package and model_package['best_hyperparameters']:
                        st.sidebar.write("- **Trained with AutoML Optimization**")

                    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    model = load_model_from_package(model_package, device)

                    st.session_state.model = model
                    st.session_state.class_names = model_package['class_names']
                    st.session_state.device = device
                    st.session_state.train_losses = model_package.get('train_losses', [])
                    st.session_state.val_losses = model_package.get('val_losses', [])
                    st.session_state.train_accuracies = model_package.get('train_accuracies', [])
                    st.session_state.val_accuracies = model_package.get('val_accuracies', [])
                    st.session_state.best_hyperparameters = model_package.get('best_hyperparameters', None)
                    st.session_state.optimization_results = model_package.get('optimization_results', None)

                    if 'transform_params' in model_package:
                        transform_params = model_package['transform_params']
                    else:
                        transform_params = {'resize': (224, 224)}

                    st.session_state.transform = transforms.Compose([
                        transforms.Resize(transform_params.get('resize', (224, 224))),
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                    ])

                except Exception as e:
                    st.sidebar.error(f"Error loading model: {str(e)}")

        else:  # Download from Google Drive
            st.sidebar.info("**Pre-trained Model Available**")
            st.sidebar.write("Download a pre-trained playing card classifier model:")

            model_drive_url = st.sidebar.text_input(
                "Google Drive Model URL",
                value="https://drive.google.com/file/d/1TBOIQHl63_BRIjdc56q_fNS4aqs69DSV/view?usp=sharing",
                placeholder="https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing",
                help="Google Drive sharing link to the trained model (.pth file)"
            )

            if st.sidebar.button("Download Pre-trained Model", type="primary"):
                if model_drive_url:
                    with st.spinner("Downloading pre-trained model..."):
                        model_package = download_model_from_drive(model_drive_url)

                    if model_package is not None:
                        try:
                            st.sidebar.success("Pre-trained model downloaded and loaded successfully")
                            st.sidebar.write(f"**Model Info:**")
                            st.sidebar.write(f"- Classes: {model_package['num_classes']}")
                            st.sidebar.write(
                                f"- Architecture: {model_package.get('model_architecture', 'SimpleCardClassifier')}")
                            st.sidebar.write(f"- Trained: {model_package.get('timestamp', 'Unknown')}")
                            if 'final_val_acc' in model_package:
                                st.sidebar.write(f"- Final Val Acc: {model_package['final_val_acc']:.2f}%")

                            # Show if it was trained with AutoML
                            if 'best_hyperparameters' in model_package and model_package['best_hyperparameters']:
                                st.sidebar.write("- **Trained with AutoML Optimization**")

                            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                            model = load_model_from_package(model_package, device)

                            st.session_state.model = model
                            st.session_state.class_names = model_package['class_names']
                            st.session_state.device = device
                            st.session_state.train_losses = model_package.get('train_losses', [])
                            st.session_state.val_losses = model_package.get('val_losses', [])
                            st.session_state.train_accuracies = model_package.get('train_accuracies', [])
                            st.session_state.val_accuracies = model_package.get('val_accuracies', [])
                            st.session_state.best_hyperparameters = model_package.get('best_hyperparameters', None)
                            st.session_state.optimization_results = model_package.get('optimization_results', None)

                            if 'transform_params' in model_package:
                                transform_params = model_package['transform_params']
                            else:
                                transform_params = {'resize': (224, 224)}

                            st.session_state.transform = transforms.Compose([
                                transforms.Resize(transform_params.get('resize', (224, 224))),
                                transforms.ToTensor(),
                                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
                            ])

                        except Exception as e:
                            st.sidebar.error(f"Error loading downloaded model: {str(e)}")
                else:
                    st.sidebar.warning("Please provide a Google Drive URL")

    # Training options
    if model_mode == "Train New Model":
        # Dataset configuration
        st.sidebar.subheader("Dataset Source")
        dataset_type = st.sidebar.radio(
            "Select Dataset Type",
            ["Zip File", "Folder"],
        )

        if dataset_type == "Zip File":
            google_drive_input = st.sidebar.text_input(
                "Google Drive Zip File URL",
                value="https://drive.google.com/file/d/1NTt7zyDpX4U_56FibCEdP30qsnDdrN-L/view?usp=sharing",
                placeholder="https://drive.google.com/file/d/YOUR_FILE_ID/view?usp=sharing",
                help="Paste your Google Drive zip file sharing link here"
            )
            is_folder = False
            st.sidebar.info("ZIP's file structure must contain train/valid/test folders")
        else:
            google_drive_input = st.sidebar.text_input(
                "Google Drive Folder URL",
                placeholder="https://drive.google.com/drive/folders/YOUR_FOLDER_ID",
                help="Paste your Google Drive folder sharing link here"
            )
            is_folder = True
            st.sidebar.info("Folder structure must contain train/valid/test subfolders")

        # Training mode selection
        st.sidebar.subheader("Training Mode")
        training_mode = st.sidebar.selectbox(
            "Choose Training Approach",
            ["AutoML Pipeline", "Manual Training"],
        )

        if training_mode == "AutoML Pipeline":
            st.sidebar.info("**AutoML Workflow:**")
            st.sidebar.write("• Data preparation with Smart Data Augmentation")
            st.sidebar.write("• Hyperparameter Optimization with Intelligent Pruning")
            st.sidebar.write("• Performance Evaluation and Final Model Training")

            n_trials = st.sidebar.slider("Optimization Trials", 20, 100, 50,
                                         help="More trials = better optimisation but longer")
        else:
            st.sidebar.subheader("Manual Training Parameters")
            num_epochs = st.sidebar.slider("Number of Training Epochs", 1, 50, 25)
            batch_size = st.sidebar.slider("Batch Size", 8, 64, 32)
            learning_rate = st.sidebar.select_slider("Learning Rate",
                                                     options=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
                                                     value=1e-3)
            optimizer_type = st.sidebar.selectbox("Optimizer", ["Adam", "AdamW", "SGD"])
            model_architecture = st.sidebar.selectbox("Model Architecture",
                                                      ["efficientnet_b0", "resnet18", "resnet34",
                                                       "mobilenetv3_small_100"])
            weight_decay = st.sidebar.select_slider("Weight Decay",
                                                    options=[1e-6, 1e-5, 1e-4, 1e-3, 1e-2],
                                                    value=1e-4)

            enable_augmentation = st.sidebar.checkbox("Enable Data Augmentation", value=True,
                                                      help="Automatically enabled for small datasets: dataset size per class < 100 ")

    # Test dataset for loaded models
    if model_mode == "Load Saved Model" and 'model' in st.session_state:
        st.sidebar.subheader("Test Dataset (Optional)")
        st.sidebar.info("To use 'Test Image Predictions', provide test images:")

        test_dataset_option = st.sidebar.radio(
            "Test Images Source",
            ["Upload Individual Images", "Google Drive Dataset"],
            help="Choose how to provide test images for predictions"
        )

        if test_dataset_option == "Google Drive Dataset":
            test_drive_input = st.sidebar.text_input(
                "Google Drive URL (for test images)",
                value="https://drive.google.com/file/d/1NTt7zyDpX4U_56FibCEdP30qsnDdrN-L/view?usp=sharing",
                placeholder="Same dataset URL as used for training",
                help="This should be the same dataset URL that was used to train this model"
            )

            test_dataset_type = st.sidebar.radio(
                "Dataset Type",
                ["Zip File", "Folder"],
                key="test_dataset_type"
            )

            if test_drive_input and st.sidebar.button("Download Test Images"):
                with st.spinner("Downloading test dataset..."):
                    temp_dir = tempfile.mkdtemp()
                    is_folder = test_dataset_type == "Folder"
                    success = download_and_extract_dataset(test_drive_input, temp_dir, is_folder)

                if success:
                    possible_test_paths = [
                        os.path.join(temp_dir, "test"),
                        os.path.join(temp_dir, "dataset", "test"),
                    ]

                    test_folder = None
                    for test_path in possible_test_paths:
                        if os.path.exists(test_path):
                            test_folder = test_path
                            break

                    if test_folder is None:
                        for root, dirs, files in os.walk(temp_dir):
                            if 'test' in dirs:
                                test_folder = os.path.join(root, 'test')
                                break

                    if test_folder and os.path.exists(test_folder):
                        st.session_state.test_folder = test_folder
                        st.sidebar.success("Test images loaded")
                        st.sidebar.write(f"Found test folder at: {test_folder}")
                    else:
                        st.sidebar.error("Test folder not found in dataset")

    # System info
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    st.sidebar.subheader("System Info")
    st.sidebar.write(f"Device: {device}")

    if torch.cuda.is_available():
        st.sidebar.success(f"GPU Available: {torch.cuda.get_device_name(0)}")
        st.sidebar.write(f"CUDA Version: {torch.version.cuda}")
    else:
        st.sidebar.warning("GPU not available. Running on CPU.")

    # Main content tabs
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "Model Training", "Download Model", "Model Evaluation",
        "Single Image Prediction", "Test Image Predictions",
        "Results Analysis", "AutoML Insights"
    ])

    with tab1:
        st.header("Model Training")

        if model_mode == "Load Saved Model":
            st.info("**Demo Mode Active** - Using pre-trained model. No training required")
            if 'model' in st.session_state:
                st.success("Pre-trained model loaded and ready to use")

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Number of Classes", len(st.session_state.class_names))
                with col2:
                    if st.session_state.val_accuracies:
                        st.metric("Best Val Accuracy", f"{max(st.session_state.val_accuracies):.2f}%")
                with col3:
                    st.metric("Device", str(st.session_state.device).upper())
                with col4:
                    if st.session_state.get('best_hyperparameters'):
                        st.metric("Training Mode", "AutoML")
                    else:
                        st.metric("Training Mode", "Manual")

                # Show AutoML details if available
                if st.session_state.get('best_hyperparameters'):
                    st.subheader("AutoML Optimization Results")
                    best_params = st.session_state.best_hyperparameters

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write("**Model Architecture:**")
                        st.code(best_params.get('model', 'Unknown'))
                        st.write("**Optimizer:**")
                        st.code(best_params.get('optimizer', 'Unknown'))
                    with col2:
                        st.write("**Learning Rate:**")
                        st.code(f"{best_params.get('lr', 0):.2e}")
                        st.write("**Weight Decay:**")
                        st.code(f"{best_params.get('weight_decay', 0):.2e}")
                    with col3:
                        st.write("**Batch Size:**")
                        st.code(best_params.get('batch_size', 'Unknown'))
                        st.write("**Dropout:**")
                        st.code(f"{best_params.get('dropout', 0):.3f}")
            else:
                st.warning("Please upload or download a trained model in the sidebar.")

        elif model_mode == "Train New Model":
            if google_drive_input:
                if training_mode == "AutoML Pipeline":
                    button_text = "Start AutoML Training Pipeline"
                    help_text = "Automatically optimize hyperparameters and train the best model"
                else:
                    button_text = "Start Manual Training"
                    help_text = "Train model with your specified parameters"

                if st.button(button_text, help=help_text, type="primary"):
                    # Download and extract dataset
                    with st.spinner("Downloading dataset..."):
                        temp_dir = tempfile.mkdtemp()
                        success = download_and_extract_dataset(google_drive_input, temp_dir, is_folder)

                    if success:
                        st.success("Dataset downloaded successfully")

                        # Find dataset structure
                        possible_paths = [
                            (os.path.join(temp_dir, "train"), os.path.join(temp_dir, "valid"),
                             os.path.join(temp_dir, "test")),
                            (os.path.join(temp_dir, "dataset", "train"), os.path.join(temp_dir, "dataset", "valid"),
                             os.path.join(temp_dir, "dataset", "test")),
                        ]

                        train_folder, valid_folder, test_folder = None, None, None
                        for train_path, valid_path, test_path in possible_paths:
                            if all(os.path.exists(path) for path in [train_path, valid_path, test_path]):
                                train_folder, valid_folder, test_folder = train_path, valid_path, test_path
                                break

                        if train_folder is None:
                            for root, dirs, files in os.walk(temp_dir):
                                if 'train' in dirs and 'valid' in dirs and 'test' in dirs:
                                    train_folder = os.path.join(root, 'train')
                                    valid_folder = os.path.join(root, 'valid')
                                    test_folder = os.path.join(root, 'test')
                                    break

                        if train_folder and all(
                                os.path.exists(folder) for folder in [train_folder, valid_folder, test_folder]):
                            st.success(f"Found dataset structure")

                            # Analyze dataset
                            train_analysis = analyze_dataset(train_folder)
                            st.write("**Dataset Analysis:**")
                            col1, col2, col3, col4 = st.columns(4)
                            with col1:
                                st.metric("Training Samples", train_analysis['total_samples'])
                            with col2:
                                st.metric("Classes", len(train_analysis['classes']))
                            with col3:
                                st.metric("Avg per Class", f"{train_analysis['avg_samples_per_class']:.1f}")
                            with col4:
                                st.metric("Min per Class", train_analysis['min_samples_per_class'])

                            # Setup transforms with smart augmentation
                            image_size = (224, 224)
                            train_transform, val_transform, augmentation_enabled = get_smart_augmentation_transforms(
                                train_analysis['avg_samples_per_class'], image_size
                            )

                            if augmentation_enabled:
                                st.info(
                                    "**Smart Augmentation Enabled** - Small dataset detected, using data augmentation")

                            # Manual override for augmentation
                            if training_mode == "Manual Training" and not enable_augmentation:
                                train_transform = val_transform
                                st.info("Data augmentation manually disabled")

                            # Create datasets
                            train_dataset = PlayingCardDataset(train_folder, transform=train_transform)
                            val_dataset = PlayingCardDataset(valid_folder, transform=val_transform)
                            test_dataset = PlayingCardDataset(test_folder, transform=val_transform)

                            # Create initial dataloaders (AutoML will recreate with optimal batch size)
                            initial_batch_size = 32 if training_mode == "AutoML Pipeline" else batch_size
                            train_loader = DataLoader(train_dataset, batch_size=initial_batch_size, shuffle=True,
                                                      num_workers=0)
                            val_loader = DataLoader(val_dataset, batch_size=initial_batch_size, shuffle=False,
                                                    num_workers=0)
                            test_loader = DataLoader(test_dataset, batch_size=initial_batch_size, shuffle=False,
                                                     num_workers=0)

                            st.write(f"- Training samples: {len(train_dataset)}")
                            st.write(f"- Validation samples: {len(val_dataset)}")
                            st.write(f"- Test samples: {len(test_dataset)}")

                            # Train the model
                            if training_mode == "AutoML Pipeline":
                                model, train_losses, val_losses, train_accuracies, val_accuracies, best_params, optimization_results = train_with_automl(
                                    train_loader, val_loader, device, n_trials=n_trials
                                )
                            else:
                                model, train_losses, val_losses, train_accuracies, val_accuracies = train_model_manual(
                                    train_loader, val_loader, num_epochs, device, learning_rate,
                                    optimizer_type, model_architecture, weight_decay
                                )
                                best_params = {
                                    'model': model_architecture,
                                    'lr': learning_rate,
                                    'batch_size': batch_size,
                                    'optimizer': optimizer_type,
                                    'weight_decay': weight_decay,
                                    'dropout': 0.2
                                }
                                optimization_results = None

                            # Save to session state
                            st.session_state.model = model
                            st.session_state.train_losses = train_losses
                            st.session_state.val_losses = val_losses
                            st.session_state.train_accuracies = train_accuracies
                            st.session_state.val_accuracies = val_accuracies
                            st.session_state.test_loader = test_loader
                            st.session_state.class_names = train_dataset.classes
                            st.session_state.transform = val_transform
                            st.session_state.device = device
                            st.session_state.test_folder = test_folder
                            st.session_state.best_hyperparameters = best_params
                            st.session_state.optimization_results = optimization_results

                            st.success("Model training completed")

                            # Show results
                            col1, col2, col3 = st.columns(3)
                            with col1:
                                st.metric("Final Training Accuracy", f"{train_accuracies[-1]:.2f}%")
                            with col2:
                                st.metric("Final Validation Accuracy", f"{val_accuracies[-1]:.2f}%")
                            with col3:
                                st.metric("Training Mode",
                                          "AutoML" if training_mode == "AutoML Pipeline" else "Manual")

                            # Training history plot
                            fig = plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
                            st.pyplot(fig)

                        else:
                            st.error("Dataset structure not found. Expected folders: train, valid, test")
            else:
                st.info("Please provide your Google Drive dataset information in the sidebar to begin training.")

    with tab2:
        st.header("Download Trained Model")

        if 'model' in st.session_state and 'class_names' in st.session_state:
            if 'train_losses' in st.session_state and st.session_state.train_losses:
                st.success("**Newly Trained Model Available for Download**")

                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Final Train Acc", f"{st.session_state.train_accuracies[-1]:.2f}%")
                with col2:
                    st.metric("Final Val Acc", f"{st.session_state.val_accuracies[-1]:.2f}%")
                with col3:
                    st.metric("Classes", len(st.session_state.class_names))
                with col4:
                    training_type = "AutoML" if st.session_state.get('best_hyperparameters') else "Manual"
                    st.metric("Training Type", training_type)
            else:
                st.info("**Pre-loaded Model Available for Download**")

            # Create model package
            transform_params = {'resize': (224, 224)}
            model_package = save_model_and_metadata(
                st.session_state.model,
                st.session_state.class_names,
                st.session_state.get('train_losses', []),
                st.session_state.get('val_losses', []),
                st.session_state.get('train_accuracies', []),
                st.session_state.get('val_accuracies', []),
                transform_params,
                st.session_state.get('best_hyperparameters'),
                st.session_state.get('optimization_results')
            )

            # Download button
            buffer = io.BytesIO()
            torch.save(model_package, buffer)
            buffer.seek(0)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"playing_card_model_{timestamp}.pth"

            st.download_button(
                label="Download Enhanced Model (.pth)",
                data=buffer.getvalue(),
                file_name=filename,
                mime="application/octet-stream",
                help="Download the trained model with all optimization data",
                key="download_model_tab",
                type="primary"
            )

            # Model details
            st.subheader("Model Details")
            architecture = st.session_state.get('best_hyperparameters', {}).get('model', 'efficientnet_b0')
            st.write(f"**Architecture:** {architecture}")
            st.write(f"**Number of Classes:** {len(st.session_state.class_names)}")
            st.write(f"**File Size:** ~{len(buffer.getvalue()) / (1024 * 1024):.1f} MB")

            if st.session_state.get('best_hyperparameters'):
                st.write("**Optimized with AutoML:** Yes")
            else:
                st.write("**Optimized with AutoML:** No")

            with st.expander("View All Classes"):
                classes = st.session_state.class_names
                cols = st.columns(4)
                for i, class_name in enumerate(classes):
                    with cols[i % 4]:
                        st.write(f"• {class_name}")

        else:
            st.warning("**No Model Available**")
            st.info("Please either train a new model or load a saved model first.")

    with tab3:
        st.header("Model Evaluation")

        if 'model' in st.session_state:
            if 'test_loader' not in st.session_state:
                st.warning("Test evaluation requires the original dataset. Only available when training a new model.")
                st.info("You can still use the 'Single Image Prediction' tab to test individual images")
            else:
                model = st.session_state.model
                test_loader = st.session_state.test_loader
                class_names = st.session_state.class_names
                device = st.session_state.device

                if st.button("Evaluate Model on Test Set"):
                    with st.spinner("Evaluating model on test set..."):
                        test_accuracy, test_preds, test_labels = calculate_accuracy(model, test_loader, device)

                    st.success(f"**Test Accuracy: {test_accuracy:.2f}%**")

                    # Classification report
                    st.subheader("Classification Report")
                    report = classification_report(test_labels, test_preds, target_names=class_names, output_dict=True)
                    report_df = pd.DataFrame(report).transpose()
                    st.dataframe(report_df, use_container_width=True)

                    # Confusion matrix
                    st.subheader("Confusion Matrix")
                    fig_cm = plot_confusion_matrix(test_labels, test_preds, class_names)
                    st.pyplot(fig_cm)
        else:
            st.info("Please train a model or load a saved model first.")

    with tab4:
        st.header("Single Image Prediction")

        if 'model' in st.session_state:
            model = st.session_state.model
            transform = st.session_state.transform
            class_names = st.session_state.class_names
            device = st.session_state.device

            uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

            if uploaded_file is not None:
                image = Image.open(uploaded_file).convert("RGB")

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Uploaded Image")
                    st.image(image, use_container_width=True)

                with col2:
                    st.subheader("Prediction Results")

                    image_tensor = preprocess_image(image, transform)
                    probabilities = predict(model, image_tensor, device)

                    # Top 5 predictions
                    top5_indices = np.argsort(probabilities)[-5:][::-1]

                    for i, idx in enumerate(top5_indices):
                        confidence = probabilities[idx] * 100
                        st.write(f"**{i + 1}. {class_names[idx]}:** {confidence:.2f}%")
                        st.progress(float(probabilities[idx]))
        else:
            st.info("Please train a model or load a saved model first.")

    with tab5:
        st.header("Test Image Predictions")

        if 'model' in st.session_state:
            model = st.session_state.model
            transform = st.session_state.transform
            class_names = st.session_state.class_names
            device = st.session_state.device

            if 'test_folder' not in st.session_state:
                st.warning("No test images available")
                if model_mode == "Load Saved Model":
                    st.info(
                        "To use this feature: Go to sidebar → 'Test Dataset' → Enter dataset URL → Download test images")
                else:
                    st.info("Use 'Single Image Prediction' tab to test individual images")
            else:
                test_folder = st.session_state.test_folder
                test_images = glob(os.path.join(test_folder, "*", "*"))
                image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif')
                test_images = [img for img in test_images if img.lower().endswith(image_extensions)]

                if not test_images:
                    st.error("No test images found")
                else:
                    st.success(f"Found {len(test_images)} test images")

                    num_test_images = st.slider("Number of test images to display", 1, min(20, len(test_images)),
                                                min(10, len(test_images)))

                    if st.button("Generate Random Test Predictions"):
                        with st.spinner("Loading random test images and making predictions..."):
                            random_test_images = get_random_test_images(test_folder, num_test_images)

                            cols_per_row = 2
                            for i in range(0, len(random_test_images), cols_per_row):
                                cols = st.columns(cols_per_row)

                                for j, col in enumerate(cols):
                                    idx = i + j
                                    if idx < len(random_test_images):
                                        image_path = random_test_images[idx]

                                        with col:
                                            try:
                                                original_image, image_tensor = preprocess_image_from_path(image_path,
                                                                                                          transform)
                                                probabilities = predict(model, image_tensor, device)

                                                fig = visualize_predictions(original_image, probabilities, class_names,
                                                                            image_path)
                                                st.pyplot(fig)
                                                st.caption(f"Image: {os.path.basename(image_path)}")
                                                plt.close(fig)
                                            except Exception as e:
                                                st.error(f"Error processing image {image_path}: {str(e)}")
        else:
            st.info("Please train a model or load a saved model first.")

    with tab6:
        st.header("Results Analysis")

        if 'model' in st.session_state:
            if st.session_state.train_losses and st.session_state.val_losses:
                st.subheader("Training History")
                train_losses = st.session_state.train_losses
                val_losses = st.session_state.val_losses
                train_accuracies = st.session_state.train_accuracies
                val_accuracies = st.session_state.val_accuracies

                fig = plot_training_history(train_losses, val_losses, train_accuracies, val_accuracies)
                st.pyplot(fig)

                # Final metrics
                st.subheader("Final Training Metrics")
                col1, col2, col3, col4 = st.columns(4)

                with col1:
                    st.metric("Final Train Loss", f"{train_losses[-1]:.4f}")
                with col2:
                    st.metric("Final Val Loss", f"{val_losses[-1]:.4f}")
                with col3:
                    st.metric("Final Train Accuracy", f"{train_accuracies[-1]:.2f}%")
                with col4:
                    st.metric("Final Val Accuracy", f"{val_accuracies[-1]:.2f}%")
            else:
                st.info("Training history not available for loaded models.")
        else:
            st.info("Please train a model or load a saved model first.")

    with tab7:
        st.header("AutoML Insights")

        if 'model' in st.session_state and st.session_state.get('best_hyperparameters'):
            st.subheader("Optimized Hyperparameters")

            best_params = st.session_state.best_hyperparameters

            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Best Model", best_params['model'])
                st.metric("Learning Rate", f"{best_params['lr']:.2e}")
            with col2:
                st.metric("Optimizer", best_params['optimizer'])
                st.metric("Weight Decay", f"{best_params['weight_decay']:.2e}")
            with col3:
                st.metric("Batch Size", best_params['batch_size'])
                st.metric("Dropout", f"{best_params['dropout']:.3f}")

            # Optimization visualization
            if st.session_state.get('optimization_results') is not None:
                st.subheader("Hyperparameter Optimization Results")

                optimization_results = st.session_state.optimization_results

                if not optimization_results.empty:
                    fig = plot_hyperparameter_optimization(optimization_results)
                    if fig:
                        st.pyplot(fig)

                    # Show best trials with accuracy column renamed
                    st.subheader("Top 5 Trials")
                    top_trials = optimization_results.nlargest(5, 'value')[
                        ['number', 'value', 'params_model', 'params_lr', 'params_optimizer']].copy()
                    top_trials.rename(columns={'value': 'accuracy'}, inplace=True)
                    st.dataframe(top_trials, use_container_width=True)

                    # Parameter distribution analysis
                    with st.expander("Parameter Analysis"):
                        if 'params_lr' in optimization_results.columns:
                            fig, axes = plt.subplots(2, 2, figsize=(12, 8))

                            # Learning rate distribution
                            axes[0, 0].hist(optimization_results['params_lr'], bins=20, alpha=0.7)
                            axes[0, 0].set_title('Learning Rate Distribution')
                            axes[0, 0].set_xlabel('Learning Rate')
                            axes[0, 0].set_ylabel('Number of Trials')
                            axes[0, 0].set_xscale('log')

                            # Model architecture performance
                            if 'params_model' in optimization_results.columns:
                                model_scores = optimization_results.groupby('params_model')['value'].agg(
                                    ['mean', 'std']).reset_index()
                                axes[0, 1].bar(model_scores['params_model'], model_scores['mean'],
                                               yerr=model_scores['std'])
                                axes[0, 1].set_title('Architecture Performance')
                                axes[0, 1].set_ylabel('Average Validation Accuracy')
                                axes[0, 1].tick_params(axis='x', rotation=45)

                            # Batch size vs performance
                            if 'params_batch_size' in optimization_results.columns:
                                batch_scores = optimization_results.groupby('params_batch_size')['value'].mean()
                                axes[1, 0].bar(batch_scores.index.astype(str), batch_scores.values)
                                axes[1, 0].set_title('Batch Size Performance')
                                axes[1, 0].set_xlabel('Batch Size')
                                axes[1, 0].set_ylabel('Average Validation Accuracy')

                            # Optimizer comparison
                            if 'params_optimizer' in optimization_results.columns:
                                opt_scores = optimization_results.groupby('params_optimizer')['value'].agg(
                                    ['mean', 'std']).reset_index()
                                axes[1, 1].bar(opt_scores['params_optimizer'], opt_scores['mean'],
                                               yerr=opt_scores['std'])
                                axes[1, 1].set_title('Optimizer Performance')
                                axes[1, 1].set_ylabel('Average Validation Accuracy')
                                axes[1, 1].tick_params(axis='x', rotation=45)

                            plt.tight_layout()
                            st.pyplot(fig)
                else:
                    st.info("No detailed optimization results available.")
            else:
                st.info("No optimization results available - this model was not trained with AutoML.")
        else:
            if 'model' not in st.session_state:
                st.info("Please train a model or load a saved model first.")
            else:
                st.info("This model was not trained with AutoML optimization.")
                st.write("AutoML insights are only available for models trained using the AutoML pipeline.")

    # Footer with instructions
    st.markdown("---")
    st.subheader("Quick Start Guide")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        **For Demo/Quick Testing:**
        1. Select "Load Saved Model" in sidebar
        2. Choose "Download from Google Drive" (pre-filled URL available)
        3. Click "Download Pre-trained Model" button
        4. Go to "Single Image Prediction" tab
        5. Upload test images and get instant predictions

        """)

    with col2:
        st.markdown("""
        **For AutoML Training:**
        1. Select "Train New Model" in sidebar
        2. Choose "AutoML Pipeline"
        3. Provide Google Drive dataset URL
        4. Set number of optimization trials (50+ recommended)
        5. Let AutoML find the best hyperparameters automatically

        **For Manual Training:**
        - Full control over all hyperparameters
        - Choose specific architecture and optimizer
        - Manual augmentation control
        """)



if __name__ == "__main__":
    main()
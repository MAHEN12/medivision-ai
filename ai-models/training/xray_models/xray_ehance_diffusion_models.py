#!/usr/bin/env python
# coding: utf-8

# # X-ray Image Enhancement and Disease Classification
# This notebook implements:
# 1. Data loading and mapping
# 2. Image preprocessing
# 3. Diffusion model training for enhancement
# 4. Image quality testing
# 5. Enhanced image classification for 19 disease categories

# ## Import Required Libraries

# In[1]:

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
from torchvision import models
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, 
                           confusion_matrix, classification_report, roc_auc_score)
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# Check GPU availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# ## 1. Data Loading and Mapping Function

# In[2]:

def load_and_map_data(image_dir, labels_csv_path, test_size=0.2, random_state=42):
    """
    Load images and map them with their corresponding disease labels.
    
    Args:
        image_dir: Directory containing X-ray images
        labels_csv_path: Path to CSV file with image_id and label columns
        test_size: Proportion of data for testing
        random_state: Random seed for reproducibility
    
    Returns:
        Dictionary containing train/test splits with mapped data
    """
    # Load labels
    labels_df = pd.read_csv(labels_csv_path)
    print(f"Total samples in labels: {len(labels_df)}")
    print(f"Number of unique diseases: {labels_df['label'].nunique()}")
    print(f"\nDisease distribution:\n{labels_df['label'].value_counts()}")
    
    # Get all image paths
    image_files = []
    valid_extensions = ('.jpg', '.jpeg', '.png', '.dcm')
    
    for file in os.listdir(image_dir):
        if file.lower().endswith(valid_extensions):
            image_id = os.path.splitext(file)[0]
            if image_id in labels_df['image_id'].values:
                image_files.append({
                    'image_path': os.path.join(image_dir, file),
                    'image_id': image_id,
                    'label': labels_df[labels_df['image_id'] == image_id]['label'].values[0]
                })
    
    # Convert to DataFrame
    data_df = pd.DataFrame(image_files)
    
    # Encode labels
    label_encoder = LabelEncoder()
    data_df['label_encoded'] = label_encoder.fit_transform(data_df['label'])
    
    # Split data
    train_df, test_df = train_test_split(
        data_df, 
        test_size=test_size, 
        stratify=data_df['label_encoded'],
        random_state=random_state
    )
    
    print(f"\nTrain set size: {len(train_df)}")
    print(f"Test set size: {len(test_df)}")
    
    return {
        'train': train_df.reset_index(drop=True),
        'test': test_df.reset_index(drop=True),
        'label_encoder': label_encoder,
        'num_classes': len(label_encoder.classes_)
    }


# ## 2. Image Preprocessing Function

# In[3]:

def preprocess_image(image_path, target_size=(256, 256), enhance=True):
    """
    Preprocess X-ray images with optional enhancement techniques.
    
    Args:
        image_path: Path to the image
        target_size: Target image dimensions
        enhance: Whether to apply histogram equalization
    
    Returns:
        Preprocessed image as numpy array
    """
    # Read image
    if image_path.endswith('.dcm'):
        import pydicom
        ds = pydicom.dcmread(image_path)
        img = ds.pixel_array.astype(np.float32)
    else:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    
    # Resize
    img = cv2.resize(img, target_size)
    
    # Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) for enhancement
    if enhance:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img.astype(np.uint8))
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add channel dimension if needed
    if len(img.shape) == 2:
        img = np.expand_dims(img, axis=-1)
    
    return img

# Batch preprocessing function
def preprocess_batch(image_paths, target_size=(256, 256)):
    """Preprocess multiple images."""
    images = []
    for path in image_paths:
        img = preprocess_image(path, target_size)
        images.append(img)
    return np.array(images)


# ## 3. Diffusion Model for Image Enhancement

# In[4]:

class SimpleDiffusionModel(nn.Module):
    """Simplified Diffusion Model for X-ray image enhancement."""
    
    def __init__(self, img_channels=1, time_dim=256, num_classes=19):
        super(SimpleDiffusionModel, self).__init__()
        
        self.time_dim = time_dim
        self.img_channels = img_channels
        
        # Time embedding
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )
        
        # Encoder
        self.enc1 = self._make_encoder_block(img_channels, 64, time_dim)
        self.enc2 = self._make_encoder_block(64, 128, time_dim)
        self.enc3 = self._make_encoder_block(128, 256, time_dim)
        
        # Bottleneck
        self.bottleneck = self._make_encoder_block(256, 512, time_dim)
        
        # Decoder
        self.dec3 = self._make_decoder_block(512, 256, time_dim)
        self.dec2 = self._make_decoder_block(256, 128, time_dim)
        self.dec1 = self._make_decoder_block(128, 64, time_dim)
        
        # Output
        self.final = nn.Conv2d(64, img_channels, kernel_size=1)
        
    def _make_encoder_block(self, in_ch, out_ch, time_dim):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )
    
    def _make_decoder_block(self, in_ch, out_ch, time_dim):
        return nn.Sequential(
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x, t):
        # Time embedding
        t = t.unsqueeze(-1).float()
        t_emb = self.time_mlp(t)
        
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        
        # Bottleneck
        b = self.bottleneck(e3)
        
        # Decoder
        d3 = self.dec3(b)
        d2 = self.dec2(d3 + e3)
        d1 = self.dec1(d2 + e2)
        
        # Output
        out = self.final(d1)
        return out

def train_diffusion_model(data_dict, epochs=10, batch_size=16, learning_rate=1e-4):
    """
    Train the diffusion model for image enhancement.
    
    Args:
        data_dict: Dictionary containing train/test data
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
    
    Returns:
        Trained model and training history
    """
    # Create dataset
    class XrayDataset(Dataset):
        def __init__(self, df, transform=None):
            self.df = df
            self.transform = transform
            
        def __len__(self):
            return len(self.df)
        
        def __getitem__(self, idx):
            img_path = self.df.iloc[idx]['image_path']
            img = preprocess_image(img_path, target_size=(256, 256))
            
            # Convert to tensor
            img = torch.FloatTensor(img).permute(2, 0, 1)
            
            # Add noise for diffusion
            noise = torch.randn_like(img) * 0.1
            noisy_img = img + noise
            
            return noisy_img, img, idx
    
    # Create data loaders
    train_dataset = XrayDataset(data_dict['train'])
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Initialize model
    model = SimpleDiffusionModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    # Training loop
    history = {'train_loss': []}
    
    print("Training Diffusion Model...")
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        
        with tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}') as pbar:
            for noisy_imgs, clean_imgs, t in pbar:
                noisy_imgs = noisy_imgs.to(device)
                clean_imgs = clean_imgs.to(device)
                t = t.to(device)
                
                # Forward pass
                outputs = model(noisy_imgs, t)
                loss = criterion(outputs, clean_imgs)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = epoch_loss / len(train_loader)
        history['train_loss'].append(avg_loss)
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}')
    
    return model, history


# ## 4. Image Quality Testing Function

# In[5]:

def test_image_quality(original_img, enhanced_img):
    """
    Test and compare image quality metrics.
    
    Args:
        original_img: Original image
        enhanced_img: Enhanced image
    
    Returns:
        Dictionary of quality metrics
    """
    # Convert to numpy if tensor
    if torch.is_tensor(original_img):
        original_img = original_img.cpu().numpy()
    if torch.is_tensor(enhanced_img):
        enhanced_img = enhanced_img.cpu().numpy()
    
    # Ensure proper shape
    if len(original_img.shape) == 4:
        original_img = original_img[0, 0]  # Take first image and channel
        enhanced_img = enhanced_img[0, 0]
    elif len(original_img.shape) == 3:
        original_img = original_img[0]
        enhanced_img = enhanced_img[0]
    
    # Calculate PSNR (Peak Signal-to-Noise Ratio)
    mse = np.mean((original_img - enhanced_img) ** 2)
    if mse == 0:
        psnr = 100
    else:
        max_pixel = 1.0
        psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    
    # Calculate SSIM (Structural Similarity Index)
    from skimage.metrics import structural_similarity as ssim
    ssim_value = ssim(original_img, enhanced_img, data_range=1.0)
    
    # Calculate contrast improvement
    contrast_original = original_img.std()
    contrast_enhanced = enhanced_img.std()
    contrast_improvement = (contrast_enhanced - contrast_original) / contrast_original * 100
    
    # Calculate edge preservation (using Sobel filter)
    sobelx = cv2.Sobel(original_img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(original_img, cv2.CV_64F, 0, 1, ksize=3)
    edge_original = np.sqrt(sobelx**2 + sobely**2).mean()
    
    sobelx = cv2.Sobel(enhanced_img, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(enhanced_img, cv2.CV_64F, 0, 1, ksize=3)
    edge_enhanced = np.sqrt(sobelx**2 + sobely**2).mean()
    
    edge_preservation = edge_enhanced / edge_original if edge_original != 0 else 0
    
    metrics = {
        'PSNR': psnr,
        'SSIM': ssim_value,
        'Contrast_Improvement_%': contrast_improvement,
        'Edge_Preservation_Ratio': edge_preservation,
        'Mean_Original': original_img.mean(),
        'Mean_Enhanced': enhanced_img.mean(),
        'Std_Original': original_img.std(),
        'Std_Enhanced': enhanced_img.std()
    }
    
    return metrics


# ## 5. Save Model Function

# In[6]:

def save_model(model, path, model_name='diffusion_model.pth'):
    """Save the trained model."""
    if not os.path.exists(path):
        os.makedirs(path)
    
    model_path = os.path.join(path, model_name)
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'img_channels': model.img_channels,
            'time_dim': model.time_dim
        }
    }, model_path)
    print(f"Model saved to {model_path}")
    return model_path

def load_model(model_path, device='cpu'):
    """Load a saved model."""
    checkpoint = torch.load(model_path, map_location=device)
    model = SimpleDiffusionModel(
        img_channels=checkpoint['model_config']['img_channels'],
        time_dim=checkpoint['model_config']['time_dim']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    print(f"Model loaded from {model_path}")
    return model


# ## 6. Generate Enhanced Images

# In[7]:

def generate_enhanced_images(model, data_dict, save_dir='enhanced_images', batch_size=16):
    """
    Generate and save enhanced images using the trained diffusion model.
    
    Args:
        model: Trained diffusion model
        data_dict: Data dictionary
        save_dir: Directory to save enhanced images
        batch_size: Batch size for processing
    
    Returns:
        DataFrame with paths to enhanced images
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    model.eval()
    enhanced_data = []
    
    # Process both train and test sets
    for split in ['train', 'test']:
        df = data_dict[split]
        
        print(f"\nEnhancing {split} images...")
        with torch.no_grad():
            for idx, row in tqdm(df.iterrows(), total=len(df)):
                # Load and preprocess image
                img = preprocess_image(row['image_path'])
                img_tensor = torch.FloatTensor(img).permute(2, 0, 1).unsqueeze(0).to(device)
                
                # Generate time step
                t = torch.tensor([idx % 100]).to(device)
                
                # Enhance image
                enhanced = model(img_tensor, t)
                enhanced = enhanced.cpu().numpy()[0, 0]
                
                # Save enhanced image
                enhanced_path = os.path.join(save_dir, f"{split}_{row['image_id']}_enhanced.png")
                enhanced_img = (enhanced * 255).astype(np.uint8)
                cv2.imwrite(enhanced_path, enhanced_img)
                
                # Store information
                enhanced_data.append({
                    'split': split,
                    'image_id': row['image_id'],
                    'original_path': row['image_path'],
                    'enhanced_path': enhanced_path,
                    'label': row['label'],
                    'label_encoded': row['label_encoded']
                })
    
    enhanced_df = pd.DataFrame(enhanced_data)
    print(f"\nTotal enhanced images: {len(enhanced_df)}")
    
    return enhanced_df


# ## 7. Multi-class Classification Model

# In[8]:

class DiseaseClassifier(nn.Module):
    """ResNet-based classifier for 19 disease categories."""
    
    def __init__(self, num_classes=19, pretrained=True):
        super(DiseaseClassifier, self).__init__()
        
        # Use ResNet18 as backbone
        self.backbone = models.resnet18(pretrained=pretrained)
        
        # Modify first conv layer for grayscale input
        self.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Modify final FC layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

def train_classifier(enhanced_df, num_classes=19, epochs=20, batch_size=32, learning_rate=1e-3):
    """
    Train the disease classification model on enhanced images.
    
    Args:
        enhanced_df: DataFrame with enhanced image paths
        num_classes: Number of disease categories
        epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
    
    Returns:
        Trained classifier and training history
    """
    # Dataset class
    class EnhancedXrayDataset(Dataset):
        def __init__(self, df, transform=None):
            self.df = df
            self.transform = transform
            
        def __len__(self):
            return len(self.df)
        
        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            
            # Load enhanced image
            img = cv2.imread(row['enhanced_path'], cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, (224, 224))
            img = img.astype(np.float32) / 255.0
            
            # Apply transforms if any
            if self.transform:
                img = self.transform(img)
            else:
                img = torch.FloatTensor(img).unsqueeze(0)
            
            label = torch.LongTensor([row['label_encoded']])[0]
            
            return img, label
    
    # Split enhanced data
    train_df = enhanced_df[enhanced_df['split'] == 'train'].reset_index(drop=True)
    test_df = enhanced_df[enhanced_df['split'] == 'test'].reset_index(drop=True)
    
    # Create datasets and loaders
    train_dataset = EnhancedXrayDataset(train_df)
    test_dataset = EnhancedXrayDataset(test_df)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Initialize model
    model = DiseaseClassifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    print("\nTraining Disease Classifier...")
    best_val_acc = 0
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        with tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]') as pbar:
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += labels.size(0)
                train_correct += predicted.eq(labels).sum().item()
                
                pbar.set_postfix({'loss': loss.item(), 'acc': 100.*train_correct/train_total})
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            with tqdm(test_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]') as pbar:
                for images, labels in pbar:
                    images, labels = images.to(device), labels.to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = outputs.max(1)
                    val_total += labels.size(0)
                    val_correct += predicted.eq(labels).sum().item()
                    
                    pbar.set_postfix({'loss': loss.item(), 'acc': 100.*val_correct/val_total})
        
        # Calculate epoch metrics
        train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        val_loss = val_loss / len(test_loader)
        val_acc = 100. * val_correct / val_total
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        
        print(f'Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        
        scheduler.step(val_loss)
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'best_classifier.pth')
    
    # Load best model
    model.load_state_dict(torch.load('best_classifier.pth'))
    
    return model, history, test_loader


# ## 8. Classification Metrics Evaluation

# In[9]:

def evaluate_classifier(model, test_loader, label_encoder, num_classes=19):
    """
    Comprehensive evaluation of the classification model.
    
    Args:
        model: Trained classifier
        test_loader: Test data loader
        label_encoder: Label encoder for class names
        num_classes: Number of disease categories
    
    Returns:
        Dictionary of evaluation metrics
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_probs = []
    
    print("\nEvaluating classifier on test set...")
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        all_labels, all_predictions, average='weighted'
    )
    
    # Per-class metrics
    per_class_precision, per_class_recall, per_class_f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average=None
    )
    
    # Confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    # Classification report
    class_names = label_encoder.classes_
    class_report = classification_report(
        all_labels, all_predictions, 
        target_names=class_names,
        output_dict=True
    )
    
    # Calculate AUC-ROC for multi-class
    try:
        # Convert labels to one-hot encoding for AUC calculation
        from sklearn.preprocessing import label_binarize
        all_labels_bin = label_binarize(all_labels, classes=list(range(num_classes)))
        auc_roc = roc_auc_score(all_labels_bin, all_probs, average='weighted', multi_class='ovr')
    except:
        auc_roc = None
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'auc_roc': auc_roc,
        'per_class_precision': per_class_precision,
        'per_class_recall': per_class_recall,
        'per_class_f1': per_class_f1,
        'confusion_matrix': cm,
        'classification_report': class_report
    }
    
    return metrics

def plot_metrics(metrics, label_encoder):
    """Visualize classification metrics."""
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Overall metrics
    ax = axes[0, 0]
    overall_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    values = [metrics[m] for m in overall_metrics]
    bars = ax.bar(overall_metrics, values)
    ax.set_title('Overall Classification Metrics')
    ax.set_ylim([0, 1])
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{val:.3f}', ha='center', va='bottom')
    
    # 2. Per-class F1 scores
    ax = axes[0, 1]
    class_names = label_encoder.classes_
    f1_scores = metrics['per_class_f1']
    y_pos = np.arange(len(class_names))
    ax.barh(y_pos, f1_scores)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel('F1 Score')
    ax.set_title('Per-Class F1 Scores')
    ax.set_xlim([0, 1])
    
    # 3. Confusion Matrix
    ax = axes[0, 2]
    cm = metrics['confusion_matrix']
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set_title('Confusion Matrix')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
    
    # 4. Precision vs Recall
    ax = axes[1, 0]
    ax.scatter(metrics['per_class_recall'], metrics['per_class_precision'])
    for i, txt in enumerate(class_names):
        ax.annotate(txt[:10], (metrics['per_class_recall'][i], metrics['per_class_precision'][i]),
                   fontsize=6, ha='right')
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision vs Recall by Class')
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    
    # 5. Class distribution in predictions
    ax = axes[1, 1]
    report = metrics['classification_report']
    supports = [report[cls]['support'] for cls in class_names if cls in report]
    ax.bar(range(len(class_names)), supports)
    ax.set_xticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=8)
    ax.set_xlabel('Disease Class')
    ax.set_ylabel('Number of Samples')
    ax.set_title('Test Set Class Distribution')
    
    # 6. Top-5 Classes by Performance
    ax = axes[1, 2]
    f1_dict = {class_names[i]: metrics['per_class_f1'][i] for i in range(len(class_names))}
    top_5 = dict(sorted(f1_dict.items(), key=lambda x: x[1], reverse=True)[:5])
    bottom_5 = dict(sorted(f1_dict.items(), key=lambda x: x[1])[:5])
    
    x = list(range(5))
    width = 0.35
    
    ax.bar([i - width/2 for i in x], list(top_5.values()), width, label='Top 5', color='green', alpha=0.7)
    ax.bar([i + width/2 for i in x], list(bottom_5.values()), width, label='Bottom 5', color='red', alpha=0.7)
    
    ax.set_xlabel('Classes')
    ax.set_ylabel('F1 Score')
    ax.set_title('Best and Worst Performing Classes')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k[:8]}" for k in top_5.keys()], rotation=45, ha='right', fontsize=8)
    ax.legend()
    
    plt.tight_layout()
    plt.show()
    
    return fig


# ## 9. Main Pipeline Execution

# In[10]:

def main_pipeline(image_dir, labels_csv_path, save_dir='models'):
    """
    Execute the complete pipeline: enhancement + classification.
    
    Args:
        image_dir: Directory containing X-ray images
        labels_csv_path: Path to labels CSV
        save_dir: Directory to save models
    
    Returns:
        Dictionary containing all models and results
    """
    
    print("="*80)
    print("X-RAY IMAGE ENHANCEMENT AND DISEASE CLASSIFICATION PIPELINE")
    print("="*80)
    
    # Step 1: Load and map data
    print("\n" + "="*40)
    print("STEP 1: Loading and Mapping Data")
    print("="*40)
    data_dict = load_and_map_data(image_dir, labels_csv_path)
    
    # Step 2: Train diffusion model
    print("\n" + "="*40)
    print("STEP 2: Training Diffusion Model")
    print("="*40)
    diffusion_model, diffusion_history = train_diffusion_model(
        data_dict, 
        epochs=10,  # Adjust as needed
        batch_size=16
    )
    
    # Step 3: Test image quality on sample images
    print("\n" + "="*40)
    print("STEP 3: Testing Image Quality")
    print("="*40)
    
    # Test on a few sample images
    sample_df = data_dict['test'].head(5)
    quality_metrics = []
    
    for idx, row in sample_df.iterrows():
        original = preprocess_image(row['image_path'])
        original_tensor = torch.FloatTensor(original).permute(2, 0, 1).unsqueeze(0).to(device)
        
        with torch.no_grad():
            t = torch.tensor([idx]).to(device)
            enhanced = diffusion_model(original_tensor, t)
        
        metrics = test_image_quality(original_tensor, enhanced)
        quality_metrics.append(metrics)
        
        print(f"\nImage {idx+1} Quality Metrics:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
    
    # Calculate average metrics
    avg_metrics = {}
    for key in quality_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in quality_metrics])
    
    print("\nAverage Quality Metrics:")
    for key, value in avg_metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Step 4: Save diffusion model
    print("\n" + "="*40)
    print("STEP 4: Saving Diffusion Model")
    print("="*40)
    diffusion_model_path = save_model(diffusion_model, save_dir, 'diffusion_model.pth')
    
    # Step 5: Generate enhanced images
    print("\n" + "="*40)
    print("STEP 5: Generating Enhanced Images")
    print("="*40)
    enhanced_df = generate_enhanced_images(diffusion_model, data_dict)
    
    # Step 6: Train classifier on enhanced images
    print("\n" + "="*40)
    print("STEP 6: Training Disease Classifier")
    print("="*40)
    classifier, classifier_history, test_loader = train_classifier(
        enhanced_df,
        num_classes=data_dict['num_classes'],
        epochs=20,  # Adjust as needed
        batch_size=32
    )
    
    # Save classifier
    classifier_path = save_model(classifier, save_dir, 'disease_classifier.pth')
    
    # Step 7: Evaluate classifier
    print("\n" + "="*40)
    print("STEP 7: Evaluating Classifier")
    print("="*40)
    evaluation_metrics = evaluate_classifier(
        classifier,
        test_loader,
        data_dict['label_encoder'],
        num_classes=data_dict['num_classes']
    )
    
    # Print evaluation results
    print("\n" + "="*30)
    print("FINAL EVALUATION RESULTS")
    print("="*30)
    print(f"Accuracy: {evaluation_metrics['accuracy']:.4f}")
    print(f"Precision: {evaluation_metrics['precision']:.4f}")
    print(f"Recall: {evaluation_metrics['recall']:.4f}")
    print(f"F1-Score: {evaluation_metrics['f1_score']:.4f}")
    if evaluation_metrics['auc_roc']:
        print(f"AUC-ROC: {evaluation_metrics['auc_roc']:.4f}")
    
    print("\nPer-Class Performance:")
    class_names = data_dict['label_encoder'].classes_
    for i, class_name in enumerate(class_names):
        print(f"  {class_name}:")
        print(f"    Precision: {evaluation_metrics['per_class_precision'][i]:.4f}")
        print(f"    Recall: {evaluation_metrics['per_class_recall'][i]:.4f}")
        print(f"    F1-Score: {evaluation_metrics['per_class_f1'][i]:.4f}")
    
    # Step 8: Visualize results
    print("\n" + "="*40)
    print("STEP 8: Visualizing Results")
    print("="*40)
    
    # Plot training history
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Diffusion model loss
    axes[0, 0].plot(diffusion_history['train_loss'])
    axes[0, 0].set_title('Diffusion Model Training Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True)
    
    # Classifier training loss
    axes[0, 1].plot(classifier_history['train_loss'], label='Train')
    axes[0, 1].plot(classifier_history['val_loss'], label='Validation')
    axes[0, 1].set_title('Classifier Training Loss')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    
    # Classifier accuracy
    axes[1, 0].plot(classifier_history['train_acc'], label='Train')
    axes[1, 0].plot(classifier_history['val_acc'], label='Validation')
    axes[1, 0].set_title('Classifier Accuracy')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].legend()
    axes[1, 0].grid(True)
    
    # Final metrics bar plot
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
    values = [evaluation_metrics[m] for m in metrics_to_plot]
    axes[1, 1].bar(metrics_to_plot, values, color=['blue', 'green', 'orange', 'red'])
    axes[1, 1].set_title('Final Classification Metrics')
    axes[1, 1].set_ylim([0, 1])
    for i, v in enumerate(values):
        axes[1, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')
    
    plt.tight_layout()
    plt.show()
    
    # Plot detailed metrics
    plot_metrics(evaluation_metrics, data_dict['label_encoder'])
    
    # Return all results
    results = {
        'data_dict': data_dict,
        'diffusion_model': diffusion_model,
        'diffusion_history': diffusion_history,
        'classifier': classifier,
        'classifier_history': classifier_history,
        'evaluation_metrics': evaluation_metrics,
        'enhanced_df': enhanced_df,
        'model_paths': {
            'diffusion': diffusion_model_path,
            'classifier': classifier_path
        }
    }
    
    print("\n" + "="*40)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*40)
    
    return results


# ## 10. Example Usage

# In[11]:

# Example usage - Update these paths with your actual data paths
if __name__ == "__main__":
    # Configuration
    IMAGE_DIR = "path/to/xray/images"  # Update with your image directory
    LABELS_CSV = "path/to/labels.csv"  # Update with your labels CSV path
    SAVE_DIR = "saved_models"
    
    # Check if paths exist (for demonstration)
    import os
    if not os.path.exists(IMAGE_DIR):
        print(f"Warning: Image directory '{IMAGE_DIR}' not found.")
        print("Please update the IMAGE_DIR variable with your actual image directory path.")
    
    if not os.path.exists(LABELS_CSV):
        print(f"Warning: Labels CSV '{LABELS_CSV}' not found.")
        print("Please update the LABELS_CSV variable with your actual labels CSV path.")
        print("\nExpected CSV format:")
        print("image_id,label")
        print("img_001,Pneumonia")
        print("img_002,COVID-19")
        print("...")
    
    # Run pipeline (uncomment when paths are correct)
    # results = main_pipeline(IMAGE_DIR, LABELS_CSV, SAVE_DIR)
    
    # Access individual components
    # diffusion_model = results['diffusion_model']
    # classifier = results['classifier']
    # metrics = results['evaluation_metrics']
    
    # Load saved models for inference
    # loaded_diffusion = load_model('saved_models/diffusion_model.pth', device)
    # loaded_classifier = load_model('saved_models/disease_classifier.pth', device)


# ## 11. Inference Functions

# In[12]:

def enhance_single_image(image_path, model, device='cpu'):
    """
    Enhance a single X-ray image using the trained diffusion model.
    
    Args:
        image_path: Path to the X-ray image
        model: Trained diffusion model
        device: Device to use for inference
    
    Returns:
        Enhanced image as numpy array
    """
    model.eval()
    
    # Preprocess image
    img = preprocess_image(image_path)
    img_tensor = torch.FloatTensor(img).permute(2, 0, 1).unsqueeze(0).to(device)
    
    # Generate enhanced image
    with torch.no_grad():
        t = torch.tensor([0]).to(device)
        enhanced = model(img_tensor, t)
        enhanced = enhanced.cpu().numpy()[0, 0]
    
    return enhanced

def predict_disease(image_path, classifier, label_encoder, enhance_first=True, 
                   diffusion_model=None, device='cpu'):
    """
    Predict disease from an X-ray image.
    
    Args:
        image_path: Path to the X-ray image
        classifier: Trained disease classifier
        label_encoder: Label encoder for disease names
        enhance_first: Whether to enhance image before classification
        diffusion_model: Diffusion model for enhancement (required if enhance_first=True)
        device: Device for inference
    
    Returns:
        Dictionary with predictions and probabilities
    """
    classifier.eval()
    
    # Enhance image if requested
    if enhance_first:
        if diffusion_model is None:
            raise ValueError("Diffusion model required for enhancement")
        enhanced = enhance_single_image(image_path, diffusion_model, device)
        img = enhanced
    else:
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        img = img.astype(np.float32) / 255.0
    
    # Resize for classifier
    img = cv2.resize(img, (224, 224))
    img_tensor = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0).to(device)
    
    # Predict
    with torch.no_grad():
        outputs = classifier(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        probs = probs.cpu().numpy()[0]
        
        # Get top-5 predictions
        top5_idx = np.argsort(probs)[-5:][::-1]
        top5_probs = probs[top5_idx]
        top5_diseases = label_encoder.inverse_transform(top5_idx)
    
    results = {
        'top_prediction': top5_diseases[0],
        'confidence': top5_probs[0],
        'top5_predictions': list(zip(top5_diseases, top5_probs)),
        'all_probabilities': {
            label_encoder.classes_[i]: probs[i] 
            for i in range(len(label_encoder.classes_))
        }
    }
    
    return results

# Example inference usage
def inference_example():
    """Example of using the trained models for inference."""
    
    # Load models
    diffusion_model = load_model('saved_models/diffusion_model.pth', device)
    classifier = load_model('saved_models/disease_classifier.pth', device)
    
    # Load label encoder (you would save this during training)
    # label_encoder = ...  # Load your saved label encoder
    
    # Enhance and classify a new image
    test_image_path = 'path/to/test/xray.jpg'
    
    # Method 1: Enhance then classify
    enhanced = enhance_single_image(test_image_path, diffusion_model, device)
    
    # Method 2: Direct prediction with enhancement
    # predictions = predict_disease(
    #     test_image_path, 
    #     classifier, 
    #     label_encoder,
    #     enhance_first=True,
    #     diffusion_model=diffusion_model,
    #     device=device
    # )
    
    # print(f"Predicted Disease: {predictions['top_prediction']}")
    # print(f"Confidence: {predictions['confidence']:.2%}")
    # print("\nTop 5 Predictions:")
    # for disease, prob in predictions['top5_predictions']:
    #     print(f"  {disease}: {prob:.2%}")


print("Notebook setup complete! Update the paths in the Example Usage section and run main_pipeline().")
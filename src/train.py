"""Training script for brain-image decoding models."""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import sys

import torchvision.models as tm

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.dataset import CustomDataset, CustomTestDataset
from src.models.decoder import Decoder
from src.models.mlp import MLP
from src.utils.preprocessing import load_data, encode_labels, one_hot_encode
from src.utils.evaluation import evaluate_decoder, evaluate_pipeline


def train_decoder(model, train_loader, num_epochs=10, learning_rate=0.001, device='cpu'):
    """
    Train the decoder model.
    
    Args:
        model: Decoder model
        train_loader: DataLoader for training data
        num_epochs: Number of training epochs
        learning_rate: Learning rate
        device: Device to train on
        
    Returns:
        List of loss values
    """
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
    
    loss_vector = []
    total_step = len(train_loader)
    
    for epoch in range(num_epochs):
        for i, (voxels, features, _) in enumerate(train_loader):
            voxels = voxels.to(device)
            features = features.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(voxels)
            loss = criterion(outputs, features)
            
            # Backward and optimize
            loss.backward()
            optimizer.step()
            
            loss_vector.append(loss.item())
            
            if (i + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{total_step}], Loss: {loss.item():.4f}')
        
        scheduler.step()
    
    return loss_vector


def train_mlp(model, feat_array, y_train_one_hot, epochs=20, batch_size=64):
    """
    Train the MLP model.
    
    Args:
        model: MLP model
        feat_array: Array of feature vectors
        y_train_one_hot: One-hot encoded labels
        epochs: Number of training epochs
        batch_size: Batch size
        
    Returns:
        List of loss values
    """
    loss_vector = []
    
    for epoch in range(epochs):
        epoch_losses = []
        for i in range(0, len(feat_array), batch_size):
            X_batch = np.array(feat_array[i:i+batch_size])
            y_batch = y_train_one_hot[i:i+batch_size]
            
            loss = model.train_step(X_batch, y_batch)
            epoch_losses.append(loss)
        
        avg_loss = np.mean(epoch_losses)
        loss_vector.append(avg_loss)
        print(f'Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}')
    
    return loss_vector


def main():
    """Main training function."""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load data
    print("Loading data...")
    dat, labels, val_labels = load_data()
    
    # Select ROI
    roi = 'V4'
    roi_idx = dat["roi_names"].tolist().index(roi)
    print(f"Using ROI: {roi} (index: {roi_idx})")
    
    # Load AlexNet
    print("Loading AlexNet...")
    alexnet = tm.alexnet(weights='AlexNet_Weights.IMAGENET1K_V1')
    alexnet.eval()
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = CustomDataset(dat, labels, roi_idx, alexnet)
    test_dataset = CustomTestDataset(dat, val_labels, roi_idx, alexnet)
    
    train_loader = torch.utils.data.DataLoader(
        dataset=train_dataset,
        batch_size=64,
        shuffle=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        dataset=test_dataset,
        batch_size=64,
        shuffle=False
    )
    
    # Get model dimensions
    vox1, feat1, _ = train_dataset[0]
    voxel_size = vox1.size()[0]
    feature_size = feat1.size()[0]
    
    print(f"Input size (voxels): {voxel_size}")
    print(f"Output size (features): {feature_size}")
    
    # Train Decoder
    print("\n" + "="*50)
    print("Training Decoder Model")
    print("="*50)
    decoder = Decoder(voxel_size, hidden_size=5000, num_classes=feature_size).to(device)
    decoder_loss = train_decoder(decoder, train_loader, num_epochs=10, device=device)
    
    # Evaluate Decoder
    print("\nEvaluating Decoder on training set...")
    train_similarity = evaluate_decoder(decoder, train_dataset, device=device)
    print(f"Training similarity: {train_similarity:.4f}")
    
    print("Evaluating Decoder on test set...")
    test_similarity = evaluate_decoder(decoder, test_dataset, device=device)
    print(f"Test similarity: {test_similarity:.4f}")
    
    # Prepare data for MLP
    print("\n" + "="*50)
    print("Preparing data for MLP training")
    print("="*50)
    
    # Extract features from training data
    feat_array = []
    for i in range(len(train_dataset)):
        _, feat, _ = train_dataset[i]
        feat_array.append(feat.numpy())
    feat_array = np.array(feat_array)
    
    # Extract features from test data
    feat_test_array = []
    for i in range(len(test_dataset)):
        _, feat, _ = test_dataset[i]
        feat_test_array.append(feat.numpy())
    feat_test_array = np.array(feat_test_array)
    
    # Encode labels
    lbl_train_encoding, label_encoder = encode_labels(labels[0])
    lbl_test_encoding = label_encoder.transform(val_labels[0])
    
    # One-hot encode
    y_train_one_hot = one_hot_encode(lbl_train_encoding)
    y_test_one_hot = one_hot_encode(lbl_test_encoding)
    
    # Get unique label names
    label_names = np.unique(labels[0])
    num_classes = len(label_names)
    
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {label_names}")
    
    # Train MLP
    print("\n" + "="*50)
    print("Training MLP Model")
    print("="*50)
    mlp = MLP(
        input_size=feature_size,
        hidden_size=768,
        output_size=num_classes,
        learning_rate=0.00001
    )
    mlp_loss = train_mlp(mlp, feat_array, y_train_one_hot, epochs=20, batch_size=64)
    
    # Evaluate MLP
    print("\nEvaluating MLP on test set...")
    test_predictions = mlp.predict(feat_test_array)
    mlp_accuracy = np.mean(test_predictions == lbl_test_encoding.astype(int))
    print(f"MLP Test Accuracy: {mlp_accuracy * 100:.2f}%")
    
    # Evaluate full pipeline
    print("\n" + "="*50)
    print("Evaluating Full Pipeline")
    print("="*50)
    
    # On training set
    train_pipeline_accuracy = evaluate_pipeline(
        decoder, mlp, train_dataset, lbl_train_encoding, label_names, device=device
    )
    print(f"Training Pipeline Accuracy: {train_pipeline_accuracy * 100:.2f}%")
    
    # On test set
    test_pipeline_accuracy = evaluate_pipeline(
        decoder, mlp, test_dataset, lbl_test_encoding, label_names, device=device
    )
    print(f"Test Pipeline Accuracy: {test_pipeline_accuracy * 100:.2f}%")
    
    # Save models
    print("\nSaving models...")
    os.makedirs('models', exist_ok=True)
    torch.save(decoder.state_dict(), 'models/decoder.pth')
    np.savez('models/mlp_weights.npz',
             w1=mlp.w1, b1=mlp.b1, w2=mlp.w2, b2=mlp.b2)
    
    print("\nTraining complete!")


if __name__ == '__main__':
    main()


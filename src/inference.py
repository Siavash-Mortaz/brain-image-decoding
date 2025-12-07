"""Inference script for using trained models to decode brain activity."""

import torch
import numpy as np
import sys
import os
import matplotlib.pyplot as plt

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.decoder import Decoder
from src.models.mlp import MLP
from src.utils.preprocessing import load_data
import torchvision.models as tm


def load_models(decoder_path='models/decoder.pth', mlp_path='models/mlp_weights.npz', 
                voxel_size=1535, feature_size=1000, hidden_size=5000, num_classes=8, device='cpu'):
    """
    Load trained models.
    
    Args:
        decoder_path: Path to decoder model weights
        mlp_path: Path to MLP weights
        voxel_size: Number of input voxels
        feature_size: Size of feature vector
        hidden_size: Decoder hidden layer size
        num_classes: Number of output classes
        device: Device to load models on
        
    Returns:
        tuple: (decoder_model, mlp_model)
    """
    # Load decoder
    decoder = Decoder(voxel_size, hidden_size, feature_size).to(device)
    decoder.load_state_dict(torch.load(decoder_path, map_location=device))
    decoder.eval()
    
    # Load MLP
    mlp = MLP(feature_size, hidden_size=768, output_size=num_classes)
    weights = np.load(mlp_path)
    mlp.w1 = weights['w1']
    mlp.b1 = weights['b1']
    mlp.w2 = weights['w2']
    mlp.b2 = weights['b2']
    
    return decoder, mlp


def predict_from_voxels(voxels, decoder, mlp, label_names, device='cpu'):
    """
    Predict image label from brain voxel activity.
    
    Args:
        voxels: Brain voxel activity (numpy array or torch tensor)
        decoder: Trained decoder model
        mlp: Trained MLP model
        label_names: Array of label names
        device: Device to run inference on
        
    Returns:
        tuple: (predicted_label, predicted_features)
    """
    # Convert to tensor if needed
    if isinstance(voxels, np.ndarray):
        voxels = torch.Tensor(voxels)
    
    # Add batch dimension if needed
    if voxels.dim() == 1:
        voxels = voxels.unsqueeze(0)
    
    voxels = voxels.to(device)
    
    # Predict features from voxels
    with torch.no_grad():
        predicted_features = decoder(voxels)
        predicted_features = predicted_features.detach().cpu().numpy().squeeze()
    
    # Predict label from features
    predicted_label_idx = mlp.predict(predicted_features)[0]
    predicted_label = label_names[predicted_label_idx]
    
    return predicted_label, predicted_features


def main():
    """Example inference usage."""
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    # Load data
    print("Loading data...")
    dat, labels, val_labels = load_data()
    
    # Get label names
    label_names = np.unique(labels[0])
    print(f"Label categories: {label_names}")
    
    # Load models
    print("Loading models...")
    try:
        decoder, mlp = load_models(device=device)
        print("Models loaded successfully!")
    except FileNotFoundError as e:
        print(f"Error: Models not found. Please train the models first using 'python src/train.py'")
        return
    
    # Example: Predict from test data
    print("\n" + "="*50)
    print("Example Predictions")
    print("="*50)
    
    roi = 'V4'
    roi_idx = dat["roi_names"].tolist().index(roi)
    
    # Get a test sample
    test_idx = 0
    voxels = torch.Tensor(dat['responses_test'][test_idx][dat["roi"] == roi_idx])
    true_label = val_labels[0, test_idx]
    
    print(f"\nTest sample {test_idx}:")
    print(f"True label: {true_label}")
    
    # Make prediction
    predicted_label, predicted_features = predict_from_voxels(
        voxels, decoder, mlp, label_names, device=device
    )
    
    print(f"Predicted label: {predicted_label}")
    print(f"Predicted features shape: {predicted_features.shape}")
    
    # Visualize the stimulus
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(dat['stimuli_test'][test_idx], cmap='gray')
    plt.title(f'Stimulus\nTrue: {true_label}, Predicted: {predicted_label}')
    plt.axis('off')
    
    plt.subplot(1, 2, 2)
    plt.plot(predicted_features)
    plt.title('Predicted Feature Vector')
    plt.xlabel('Feature Dimension')
    plt.ylabel('Feature Value')
    plt.tight_layout()
    plt.savefig('results/prediction_example.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved to results/prediction_example.png")


if __name__ == '__main__':
    main()


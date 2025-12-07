"""Evaluation utilities for model performance."""

import numpy as np
import torch


def calculate_similarity(y_true, y_pred):
    """
    Calculate cosine similarity between true and predicted feature vectors.
    
    Args:
        y_true: True feature vector
        y_pred: Predicted feature vector
        
    Returns:
        Cosine similarity score (0-1)
    """
    if isinstance(y_true, torch.Tensor):
        y_true = y_true.detach().cpu().numpy()
    if isinstance(y_pred, torch.Tensor):
        y_pred = y_pred.detach().cpu().numpy()
    
    # Handle single samples
    if y_true.ndim == 1:
        y_true = y_true.reshape(1, -1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(1, -1)
    
    n1 = np.linalg.norm(y_true, axis=1, keepdims=True)
    n2 = np.linalg.norm(y_pred, axis=1, keepdims=True)
    similarity = np.sum(y_true * y_pred, axis=1) / (n1.squeeze() * n2.squeeze())
    
    return similarity


def evaluate_decoder(model, dataset, device='cpu'):
    """
    Evaluate decoder model on a dataset using cosine similarity.
    
    Args:
        model: Trained decoder model
        dataset: Dataset to evaluate on
        device: Device to run evaluation on
        
    Returns:
        Mean cosine similarity score
    """
    model.eval()
    similarities = []
    
    with torch.no_grad():
        for i in range(len(dataset)):
            voxels, features, _ = dataset[i]
            voxels = voxels.to(device)
            features = features.to(device)
            
            predicted_features = model(voxels.unsqueeze(0))
            similarity = calculate_similarity(features, predicted_features)
            similarities.append(similarity.item() if isinstance(similarity, torch.Tensor) else similarity)
    
    return np.mean(similarities)


def evaluate_pipeline(decoder_model, mlp_model, dataset, labels, label_names, device='cpu'):
    """
    Evaluate the full pipeline: decoder + MLP classifier.
    
    Args:
        decoder_model: Trained decoder model
        mlp_model: Trained MLP model
        dataset: Dataset to evaluate on
        labels: True labels (numerical)
        label_names: Array of label names
        device: Device to run evaluation on
        
    Returns:
        Accuracy score
    """
    decoder_model.eval()
    predictions = []
    
    with torch.no_grad():
        for i in range(len(dataset)):
            voxels, _, _ = dataset[i]
            voxels = voxels.to(device)
            
            # Predict features from voxels
            predicted_features = decoder_model(voxels.unsqueeze(0))
            predicted_features = predicted_features.detach().cpu().numpy().squeeze()
            
            # Predict label from features
            predicted_label = mlp_model.predict(predicted_features)
            predictions.append(predicted_label[0])
    
    predictions = np.array(predictions)
    accuracy = np.mean(predictions == labels.astype(int))
    
    return accuracy


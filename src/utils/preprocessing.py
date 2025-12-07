"""Data preprocessing utilities."""

import numpy as np
import os
import urllib.request
from sklearn.preprocessing import LabelEncoder


def load_data(data_dir='data'):
    """
    Load the Kay dataset (stimuli, responses, labels).
    
    Args:
        data_dir: Directory where data files are stored
        
    Returns:
        tuple: (dat, labels, val_labels)
            - dat: Dictionary containing stimuli, responses, and ROI information
            - labels: Training labels
            - val_labels: Validation labels
    """
    # Download data files if they don't exist
    files = {
        'kay_labels.npy': 'https://osf.io/r638s/download',
        'kay_labels_val.npy': 'https://osf.io/yqb3e/download',
        'kay_images.npz': 'https://osf.io/ymnjv/download'
    }
    
    for fname, url in files.items():
        filepath = os.path.join(data_dir, fname)
        if not os.path.exists(filepath):
            print(f"Downloading {fname}...")
            urllib.request.urlretrieve(url, filepath)
            print(f"Downloaded {fname}")
    
    # Load data
    with np.load(os.path.join(data_dir, 'kay_images.npz')) as dobj:
        dat = dict(**dobj)
    
    labels = np.load(os.path.join(data_dir, 'kay_labels.npy'))
    val_labels = np.load(os.path.join(data_dir, 'kay_labels_val.npy'))
    
    return dat, labels, val_labels


def encode_labels(labels):
    """
    Encode string labels to numerical values.
    
    Args:
        labels: Array of string labels
        
    Returns:
        Encoded numerical labels
    """
    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)
    return encoded_labels, label_encoder


def one_hot_encode(y):
    """
    Convert numerical labels to one-hot encoding.
    
    Args:
        y: Array of numerical labels
        
    Returns:
        One-hot encoded labels
    """
    n_classes = len(np.unique(y))
    encoded_labels = np.zeros((len(y), n_classes))
    for i, label in enumerate(y):
        encoded_labels[i, int(label)] = 1
    return encoded_labels


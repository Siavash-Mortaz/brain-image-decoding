"""Custom dataset classes for brain-image decoding."""

import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
from torchvision.models.feature_extraction import create_feature_extractor


class CustomDataset(Dataset):
    """Training dataset that extracts features from images and returns brain activity, image features, and labels."""
    
    def __init__(self, dat, labels, roi_idx, alexnet):
        """
        Initialize the dataset.
        
        Args:
            dat: Dictionary containing stimuli and responses
            labels: Array of labels
            roi_idx: Index of the ROI (Region of Interest)
            alexnet: Pre-trained AlexNet model
        """
        self.dat = dat
        self.labels = labels
        self.roi_idx = roi_idx
        self.alexnet = alexnet
        self.size = dat['stimuli'].shape[0]
        
        # Image preprocessing pipeline
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Feature extractor
        self.feature_extractor = create_feature_extractor(
            alexnet, return_nodes=['classifier.6']
        )
    
    def __getitem__(self, index):
        """
        Get a single data sample.
        
        Args:
            index: Index of the sample
            
        Returns:
            tuple: (voxels, features, label)
                - voxels: Brain activity vector
                - features: AlexNet feature vector
                - label: Image label
        """
        # Select image (stimuli)
        im = self.dat['stimuli'][index]
        
        # Convert to RGB and preprocess
        nim = np.stack([im, im, im], axis=2) * 255
        pim = Image.fromarray(np.uint8(nim))
        input_tensor = self.preprocess(pim)
        input_batch = input_tensor.unsqueeze(0)
        
        # Get AlexNet feature vector
        with torch.no_grad():
            out = self.feature_extractor(input_batch)
        y = out['classifier.6'].detach().squeeze()
        
        # Select vector of voxels
        responses = self.dat['responses'][index]
        x = torch.Tensor(responses[self.dat["roi"] == self.roi_idx])
        
        lbl = self.labels[0, index]
        
        return x, y, lbl
    
    def __len__(self):
        return self.size


class CustomTestDataset(Dataset):
    """Test dataset that extracts features from images and returns brain activity, image features, and labels."""
    
    def __init__(self, dat, labels, roi_idx, alexnet):
        """
        Initialize the test dataset.
        
        Args:
            dat: Dictionary containing test stimuli and responses
            labels: Array of validation labels
            roi_idx: Index of the ROI (Region of Interest)
            alexnet: Pre-trained AlexNet model
        """
        self.dat = dat
        self.labels = labels
        self.roi_idx = roi_idx
        self.alexnet = alexnet
        self.size = dat['stimuli_test'].shape[0]
        
        # Image preprocessing pipeline
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        # Feature extractor
        self.feature_extractor = create_feature_extractor(
            alexnet, return_nodes=['classifier.6']
        )
    
    def __getitem__(self, index):
        """
        Get a single test data sample.
        
        Args:
            index: Index of the sample
            
        Returns:
            tuple: (voxels, features, label)
                - voxels: Brain activity vector
                - features: AlexNet feature vector
                - label: Image label
        """
        # Select image (stimuli)
        im = self.dat['stimuli_test'][index]
        
        # Convert to RGB and preprocess
        nim = np.stack([im, im, im], axis=2) * 255
        pim = Image.fromarray(np.uint8(nim))
        input_tensor = self.preprocess(pim)
        input_batch = input_tensor.unsqueeze(0)
        
        # Get AlexNet feature vector
        with torch.no_grad():
            out = self.feature_extractor(input_batch)
        y = out['classifier.6'].detach().squeeze()
        
        # Select vector of voxels
        responses = self.dat['responses_test'][index]
        x = torch.Tensor(responses[self.dat["roi"] == self.roi_idx])
        
        lbl = self.labels[0, index]
        
        return x, y, lbl
    
    def __len__(self):
        return self.size


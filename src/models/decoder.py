"""Decoder model to predict image features from brain activity."""

import torch
import torch.nn as nn


class Decoder(nn.Module):
    """
    Decoder neural network that predicts image features from brain voxel activity.
    
    The model takes brain activity (voxels) as input and predicts the corresponding
    AlexNet feature vector that would be extracted from the image the person saw.
    """
    
    def __init__(self, input_size, hidden_size, num_classes):
        """
        Initialize the Decoder model.
        
        Args:
            input_size: Number of input voxels
            hidden_size: Size of hidden layers
            num_classes: Number of output features (AlexNet feature vector size)
        """
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.relu1 = nn.ReLU()
        
        # Additional hidden layers
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.relu2 = nn.ReLU()
        
        self.fc4 = nn.Linear(hidden_size, hidden_size)
        self.relu3 = nn.ReLU()
        
        self.fc5 = nn.Linear(hidden_size, hidden_size)
        self.relu4 = nn.ReLU()
        
        self.fc2 = nn.Linear(hidden_size, num_classes)
    
    def forward(self, x):
        """
        Forward pass through the decoder.
        
        Args:
            x: Input tensor of brain voxel activity
            
        Returns:
            Predicted image feature vector
        """
        out = self.fc1(x)
        out = self.relu1(out)
        
        out = self.fc3(out)
        out = self.relu2(out)
        
        out = self.fc4(out)
        out = self.relu3(out)
        
        out = self.fc5(out)
        out = self.relu4(out)
        
        out = self.fc2(out)
        return out


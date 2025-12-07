"""Multi-Layer Perceptron for image label classification from features."""

import numpy as np


class MLP:
    """
    Multi-Layer Perceptron implemented in NumPy for predicting image labels from features.
    
    This is a simple 2-layer neural network with ReLU activation in the hidden layer
    and softmax activation in the output layer for multi-class classification.
    """
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.00001):
        """
        Initialize the MLP model.
        
        Args:
            input_size: Size of input feature vector (AlexNet features: 1000)
            hidden_size: Size of hidden layer
            output_size: Number of output classes
            learning_rate: Learning rate for gradient descent
        """
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.learning_rate = learning_rate
        
        # Initialize weights and biases
        np.random.seed(42)
        self.w1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.w2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
    
    @staticmethod
    def relu(x):
        """ReLU activation function."""
        return np.maximum(0, x)
    
    @staticmethod
    def relu_deriv(x):
        """Derivative of ReLU for backpropagation."""
        return x > 0
    
    @staticmethod
    def softmax(x):
        """Softmax activation function."""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, x_batch):
        """
        Forward propagation.
        
        Args:
            x_batch: Batch of input features
            
        Returns:
            tuple: (hidden_layer_input, hidden_layer_output, output_layer_input, predicted_probs)
        """
        hidden_layer_input = np.dot(x_batch, self.w1) + self.b1
        hidden_layer_output = self.relu(hidden_layer_input)
        output_layer_input = np.dot(hidden_layer_output, self.w2) + self.b2
        predicted_probs = self.softmax(output_layer_input)
        
        return hidden_layer_input, hidden_layer_output, output_layer_input, predicted_probs
    
    def train_step(self, x_batch, y_batch):
        """
        Perform one training step (forward + backward + update).
        
        Args:
            x_batch: Batch of input features
            y_batch: Batch of one-hot encoded labels
            
        Returns:
            Loss value for this batch
        """
        # Forward pass
        hidden_layer_input, hidden_layer_output, output_layer_input, predicted_probs = self.forward(x_batch)
        
        # Compute loss (cross-entropy)
        loss = -np.mean(np.log(predicted_probs[range(len(x_batch)), np.argmax(y_batch, axis=1)]))
        
        # Backward pass
        output_error = predicted_probs - y_batch
        hidden_error = np.dot(output_error, self.w2.T) * self.relu_deriv(hidden_layer_output)
        
        # Update weights and biases using gradient descent
        self.w2 -= self.learning_rate * np.dot(hidden_layer_output.T, output_error)
        self.b2 -= self.learning_rate * np.sum(output_error, axis=0, keepdims=True)
        self.w1 -= self.learning_rate * np.dot(x_batch.T, hidden_error)
        self.b1 -= self.learning_rate * np.sum(hidden_error, axis=0, keepdims=True)
        
        return loss
    
    def predict(self, x):
        """
        Make predictions on input data.
        
        Args:
            x: Input features
            
        Returns:
            Predicted class indices
        """
        # Handle single sample
        if x.ndim == 1:
            x = x.reshape(1, -1)
        
        hidden_layer_input = np.dot(x, self.w1) + self.b1
        hidden_layer_output = self.relu(hidden_layer_input)
        output_layer_input = np.dot(hidden_layer_output, self.w2) + self.b2
        predicted_labels = np.argmax(self.softmax(output_layer_input), axis=1)
        
        return predicted_labels


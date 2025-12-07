# Brain-Image Decoding with Deep Neural Networks

A deep learning project that decodes brain activity (fMRI voxels) to predict what images a person saw. This project implements a two-stage approach: first predicting image features from brain activity, then classifying those features into semantic categories.

## 🧠 Overview

This project demonstrates how deep neural networks can be used to decode visual information from brain activity. The system uses:

1. **AlexNet** for extracting high-level features from images
2. **Decoder Network** to predict image features from brain voxel activity
3. **Multi-Layer Perceptron (MLP)** to classify images into semantic categories from predicted features

The model achieves:
- **~83%** cosine similarity in feature prediction on training data
- **~80%** cosine similarity in feature prediction on test data
- **~64%** accuracy in direct label classification from features
- **~42-46%** accuracy in end-to-end pipeline (voxels → features → labels)

![Architecture Diagram](docs/images/architecture.jpg)
*System architecture showing the two-stage decoding pipeline*

## 📁 Project Structure

```
brain-image-decoding/
├── src/
│   ├── data/
│   │   ├── __init__.py
│   │   └── dataset.py          # Custom dataset classes
│   ├── models/
│   │   ├── __init__.py
│   │   ├── decoder.py          # Decoder model (voxels → features)
│   │   └── mlp.py              # MLP classifier (features → labels)
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── preprocessing.py    # Data loading and preprocessing
│   │   └── evaluation.py       # Evaluation metrics
│   └── train.py                # Main training script
├── notebooks/
│   └── DNN_Project.ipynb       # Original Jupyter notebook
├── data/                       # Data directory (downloaded automatically)
├── models/                     # Saved model weights
├── docs/
│   ├── Report.pdf             # Project report
│   └── images/                # Figures and visualizations
├── requirements.txt            # Python dependencies
├── .gitignore
└── README.md
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, but recommended for faster training)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Siavash-Mortaz/brain-image-decoding.git
   cd brain-image-decoding
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Data

The project uses the [Kay et al. (2008)](https://osf.io/ymnjv/) dataset, which will be automatically downloaded when you run the training script. The dataset includes:
- Natural images (128×128 grayscale)
- Corresponding fMRI brain responses
- Image labels (8 semantic categories: animal, artifact, entity, fruit, fungus, geological formation, person, plant)

## 📖 Usage

### Training the Models

Run the main training script to train both the decoder and MLP models:

```bash
python src/train.py
```

This will:
1. Download the dataset (if not already present)
2. Load and preprocess the data
3. Train the decoder model (voxels → features)
4. Train the MLP classifier (features → labels)
5. Evaluate both models and the full pipeline
6. Save trained models to the `models/` directory

### Using the Jupyter Notebook

You can also explore the project interactively using the original notebook:

```bash
jupyter notebook notebooks/DNN_Project.ipynb
```

## 🏗️ Architecture

### Decoder Model
- **Input**: Brain voxel activity (1535 voxels for V4 ROI)
- **Architecture**: 5-layer fully connected network with ReLU activations
- **Output**: AlexNet feature vector (1000 dimensions)
- **Loss**: Mean Squared Error (MSE)
- **Optimizer**: Adam with learning rate scheduling

### MLP Classifier
- **Input**: AlexNet feature vector (1000 dimensions)
- **Architecture**: 2-layer network (1000 → 768 → 8)
- **Output**: 8 semantic categories
- **Loss**: Cross-entropy
- **Optimizer**: Gradient descent

![AlexNet Architecture](docs/images/alexnet.jpg)
![MLP Architecture](docs/images/mlp.jpg)
![Decoder Architecture](docs/images/decoder.jpg)
*Detailed architecture of the AlexNet feature extractor, Decoder, and MLP models*

## 📊 Results

### Decoder Performance
- **Training Similarity**: ~83.3% (cosine similarity)
- **Test Similarity**: ~80.4% (cosine similarity)

### MLP Performance
- **Test Accuracy**: ~64.2% (direct classification from features)

### Full Pipeline Performance
- **Training Accuracy**: ~46.4% (voxels → features → labels)
- **Test Accuracy**: ~41.7% (voxels → features → labels)

![Training Loss](docs/images/training_loss.png)

*Training loss curves for the Decoder and MLP models*

![Results Comparison](docs/images/results_comparison.jpg)
*Loss function values for ROI V1, V2, V3 and V4.*

## 🔬 Methodology

1. **Feature Extraction**: Pre-trained AlexNet extracts 1000-dimensional feature vectors from images
2. **Decoder Training**: Neural network learns to map brain voxel patterns to image features
3. **Classifier Training**: MLP learns to classify images into semantic categories from features
4. **Evaluation**: Models are evaluated both independently and as a complete pipeline

![Example Prediction](docs/images/example_prediction.jpg)

*Example of brain activity decoding - showing original stimulus, predicted features, and classification result*

## 🛠️ Technologies

- **PyTorch**: Deep learning framework for the decoder model
- **NumPy**: Numerical computations for the MLP
- **scikit-learn**: Label encoding utilities
- **torchvision**: Pre-trained AlexNet model
- **Matplotlib**: Visualization

## 📝 Key Features

- ✅ Modular code structure for easy extension
- ✅ Automatic data downloading
- ✅ GPU support for faster training
- ✅ Comprehensive evaluation metrics
- ✅ Model checkpointing
- ✅ Well-documented code

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 👤 Author

**Siavash Mortaz Hejri**

- GitHub: [@Siavash-Mortaz](https://github.com/Siavash-Mortaz)
- Project: [brain-image-decoding](https://github.com/Siavash-Mortaz/brain-image-decoding)

This project was developed as part of the **Deep Neural Networks and Learning Systems** module for the **MSc in Artificial Intelligence** program at **Sheffield Hallam University**, where it received a **merit** grade.

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- **Dr. Alejandro Jiménez Rodríguez** - Course instructor for Deep Neural Networks and Learning Systems at Sheffield Hallam University
- **Sheffield Hallam University** - For providing the academic framework and resources
- Dataset: Kay, K. N., Naselaris, T., Prenger, R. J., & Gallant, J. L. (2008). *Identifying natural images from human brain activity*. Nature, 452(7185), 352-355.
- AlexNet: Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). *ImageNet classification with deep convolutional neural networks*. NIPS.

## 📧 Contact

For questions or suggestions, please open an issue on [GitHub](https://github.com/Siavash-Mortaz/brain-image-decoding).

---

**Note**: This project is for research and educational purposes. The models are trained on a specific dataset and may not generalize to other brain imaging data without retraining.


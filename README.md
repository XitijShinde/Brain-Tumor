# Brain Tumor Classification Using ResNet-50

<p align="center">
  <h2 align="center">Brain Tumor Classification Using Deep Learning</h2>
  <p align="center">
    MRI-Based Classification of Brain Tumors Using ResNet-50 and Transfer Learning
  </p>
</p>

---

## 1. Project Overview

Brain tumors are abnormal growths of cells within the brain. Accurate identification and classification of brain tumors are important for supporting medical diagnosis and treatment planning.

This project focuses on developing a deep learning-based brain tumor classification system using Magnetic Resonance Imaging (MRI) images and a ResNet-50 Convolutional Neural Network (CNN) architecture.

The proposed model classifies brain MRI images into four categories:

1. Glioma
2. Meningioma
3. No Tumor
4. Pituitary

The system uses transfer learning with ImageNet-pretrained ResNet-50 weights to extract meaningful features from MRI images and classify them into their respective categories.

**Model:** ResNet-50  
**Framework:** PyTorch  
**Input:** Brain MRI Images  
**Output:** Four-class classification

**Current Test Accuracy: 97.42%**

> Disclaimer: This is an academic project and is not a medical device. Its predictions are not a substitute for professional medical diagnosis.

---

## 2. Project Objectives

- Develop a deep learning model for brain tumor classification using MRI images.
- Implement ResNet-50 architecture using PyTorch.
- Apply transfer learning to improve classification performance.
- Perform image preprocessing and data augmentation.
- Train and fine-tune the model using a two-stage training strategy.
- Evaluate model performance using accuracy, precision, recall and F1-score.
- Generate a confusion matrix to analyze classification performance.
- Prepare the trained model for future integration with a web application.

---

## 3. Dataset Description

The project uses the Brain Tumor MRI Dataset available on Kaggle.

**Dataset Name:** Brain Tumor MRI Dataset

**Dataset Source:** [Kaggle - Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

The dataset contains MRI images belonging to four classes.

| Class | Description |
|---|---|
| Glioma | MRI images showing glioma tumors |
| Meningioma | MRI images showing meningioma tumors |
| No Tumor | MRI images without a detected tumor |
| Pituitary | MRI images showing pituitary tumors |

### Dataset Splitting

The dataset is divided into three subsets:

- **Training Set:** Used for training the deep learning model.
- **Validation Set:** Used to monitor training performance and select the best model.
- **Testing Set:** Used for final evaluation of the trained model.

A `split.csv` file defines the dataset organization.

The CSV file contains the following columns:

- `relative_path`
- `label`
- `split`

The supplied split file is used without modifying its original contents.

---

## 4. Technologies and Tools Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| PyTorch | Deep learning framework |
| Torchvision | ResNet-50 architecture and image transformations |
| NumPy | Numerical operations |
| Pandas | Dataset and CSV handling |
| Scikit-learn | Model evaluation metrics |
| Matplotlib | Visualization |
| Seaborn | Confusion matrix visualization |
| PIL | Image processing |
| KaggleHub | Dataset downloading |
| Git | Version control |
| GitHub | Source code collaboration |
| VS Code | Development environment |

---

## 5. Proposed Model Architecture

### ResNet-50

ResNet-50 is a 50-layer deep convolutional neural network based on residual learning.

It uses skip connections, which allow information and gradients to flow through deeper network layers. This helps address the vanishing gradient problem and enables effective training of deep neural networks.

In this project, ResNet-50 is used as the feature extraction and classification architecture.

### Transfer Learning

The model uses pretrained ImageNet weights.

The original final fully connected classification layer is replaced with a new fully connected layer containing four output neurons.

Each output neuron represents one of the four brain MRI classification categories:

- Glioma
- Meningioma
- No Tumor
- Pituitary

The model produces classification scores for the four categories, and the category with the highest score is selected as the predicted class.

### Two-Stage Training Strategy

The model is trained using two stages.

**Stage 1: Classification Head Training**

- The pretrained ResNet-50 backbone is frozen.
- Only the final fully connected classification layer is trained.
- Learning rate: 0.001
- Training duration: 3 epochs.

**Stage 2: Fine-Tuning**

- The complete ResNet-50 network is unfrozen.
- Both the backbone and classification layer are fine-tuned.
- Backbone learning rate: 0.0001.
- Classification layer learning rate: 0.001.
- Maximum training duration: 20 epochs.
- Cosine learning-rate scheduling with warm-up.
- Early stopping based on validation macro-F1.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | ResNet-50 |
| Pretrained Weights | ImageNet |
| Input Image Size | 224 × 224 |
| Batch Size | 32 |
| Optimizer | AdamW |
| Weight Decay | 0.0001 |
| Loss Function | Cross Entropy Loss |
| Random Seed | 42 |
| Gradient Clipping | 1.0 |
| Mixed Precision | Automatic Mixed Precision (AMP) |
| Early Stopping Patience | 5 |

---

## 6. Image Preprocessing and Data Augmentation

MRI images undergo preprocessing before being passed to the ResNet-50 model.

### Preprocessing Steps

1. Resize images to 224 × 224 pixels.
2. Convert images into RGB format.
3. Convert images into PyTorch tensors.
4. Normalize image pixel values using ImageNet mean and standard deviation.

### Data Augmentation

Data augmentation is applied to training images to improve the model's ability to generalize.

The augmentation techniques include:

- Random horizontal flipping.
- Random rotation up to 10 degrees.
- Random brightness adjustment.
- Random contrast adjustment.

Validation and testing images use evaluation transformations without random augmentation.

---

## 7. Project Structure

```text
brain-tumor-resnet/
│
├── ml/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── predict.py
│
├── outputs/
│   ├── evaluation/
│   │   └── confusion_matrix.png
│   │
│   └── trained model checkpoints
│
├── split.csv
├── requirements.txt
├── README.md
└── .gitignore
```

The `ml` directory contains the machine learning implementation, while the `outputs` directory stores generated evaluation results and model checkpoints.

---

## 8. Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/XitijShinde/Brain-Tumor.git
```

### Step 2: Navigate to the Project Directory

```bash
cd Brain-Tumor
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Prepare the Dataset

The project uses KaggleHub to download the Brain Tumor MRI Dataset.

Ensure that Kaggle authentication is configured and the dataset is accessible.

Make sure the supplied `split.csv` file is present in the project root directory.

---

## 9. Model Training

Run the following command from the project root directory:

```bash
python -m ml.train --model resnet50 --output-dir outputs/resnet50
```

This starts the ResNet-50 training process using the configured training and validation datasets.

### Smoke Testing

To verify the training pipeline without performing full training, run:

```bash
python -m ml.train --model resnet50 --smoke-test --output-dir outputs/smoke_test
```

Smoke testing uses a small subset of the dataset to check whether the training pipeline works correctly.

**Note:** Smoke-test results are not used as final model performance results.

---

## 10. Model Evaluation

After completing model training, the trained ResNet-50 model is evaluated using the test dataset.

Run:

```bash
python -m ml.evaluate
```

The evaluation process calculates:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

The test dataset contains 1,085 MRI images.

### Evaluation Metrics

**Accuracy**

Measures the percentage of correctly classified images among all tested images.

**Precision**

Measures how many images predicted as a particular class actually belong to that class.

**Recall**

Measures how many actual images belonging to a particular class are correctly identified.

**F1-Score**

Represents the harmonic mean of precision and recall.

**Macro Average**

Calculates the metric independently for each class and then takes the average, giving equal importance to all four categories.

---

## 11. Confusion Matrix

A confusion matrix is an important evaluation tool used to analyze the classification performance of a machine learning model.

It compares the actual class labels with the predicted class labels.

Since this project contains four classification categories, the confusion matrix consists of four rows and four columns.

### Actual Confusion Matrix

The following confusion matrix was generated using the trained ResNet-50 model on the test dataset.

| Actual / Predicted | Glioma | Meningioma | No Tumor | Pituitary |
|---|---:|---:|---:|---:|
| **Glioma** | **268** | 8 | 3 | 0 |
| **Meningioma** | 0 | **257** | 0 | 4 |
| **No Tumor** | 0 | 7 | **238** | 0 |
| **Pituitary** | 0 | 6 | 0 | **294** |

### Confusion Matrix Visualization

![Brain Tumor Classification Confusion Matrix](outputs/evaluation/confusion_matrix.png)

### Interpretation of the Confusion Matrix

- **Rows:** Represent the actual classification categories.
- **Columns:** Represent the predicted classification categories.
- **Diagonal values:** Represent correctly classified MRI images.
- **Off-diagonal values:** Represent incorrectly classified MRI images.

### Class-wise Correct Predictions

| Class | Correct Predictions | Total Images |
|---|---:|---:|
| Glioma | 268 | 279 |
| Meningioma | 257 | 261 |
| No Tumor | 238 | 245 |
| Pituitary | 294 | 300 |
| **Total** | **1,057** | **1,085** |

The model correctly classified 1,057 MRI images and incorrectly classified 28 MRI images.

The confusion matrix shows that most predictions fall along the diagonal, indicating strong classification performance across the four categories.

---

## 12. Final Model Performance

The trained ResNet-50 model achieved the following results on the test dataset.

### Overall Evaluation Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | **97.42%** |
| Macro Precision | **97.46%** |
| Macro Recall | **97.42%** |
| Macro F1-Score | **97.41%** |
| Correct Predictions | **1,057** |
| Incorrect Predictions | **28** |
| Total Test Images | **1,085** |

### Class-wise Classification Report

| Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Glioma | 1.00 | 0.96 | 0.98 | 279 |
| Meningioma | 0.92 | 0.98 | 0.95 | 261 |
| No Tumor | 0.99 | 0.97 | 0.98 | 245 |
| Pituitary | 0.99 | 0.98 | 0.98 | 300 |

### Performance Analysis

The ResNet-50 model achieved an overall test accuracy of 97.42%, demonstrating strong classification performance on the evaluated test dataset.

The Glioma and Pituitary categories achieved F1-scores of 0.98, while the Meningioma category achieved an F1-score of 0.95.

The Meningioma class has comparatively lower precision, indicating that some images predicted as meningioma actually belong to other categories.

Overall, the evaluation results indicate that the model performs well across all four classification categories on the specified test dataset.

---

## 13. Hardware Requirements

The project can be executed using either a CPU or a CUDA-compatible NVIDIA GPU.

A GPU is recommended for faster model training.

**Development Hardware:**

| Component | Specification |
|---|---|
| GPU | NVIDIA GeForce RTX 2050 |
| Deep Learning Framework | PyTorch |
| Processing | CUDA GPU when available |

---

## 14. Future Scope

The project can be extended with the following features:

1. Develop a user-friendly web interface using React.
2. Integrate the trained ResNet-50 model with a FastAPI backend.
3. Allow users to upload brain MRI images for prediction.
4. Implement Grad-CAM visualization to explain model predictions.
5. Improve classification performance using additional datasets and model optimization.
6. Add more evaluation visualizations and performance analysis.
7. Implement a complete application workflow for MRI image classification.

---

## 15. Limitations and Disclaimer

This project is developed for academic and educational purposes.

The model is an experimental deep learning system trained and evaluated on a specific MRI dataset. Its performance on other datasets, scanners, imaging protocols or real-world clinical populations may differ.

The model is not a certified medical device and must not be used as a substitute for professional medical diagnosis, medical advice or treatment decisions.

---

## 16. Repository Information

**Project Name:** Brain Tumor Classification Using ResNet-50

**GitHub Repository:** [XitijShinde/Brain-Tumor](https://github.com/XitijShinde/Brain-Tumor)

**Development Branch:** `brain-tumor-resnet`

**Primary Language:** Python

**Deep Learning Framework:** PyTorch

**Model Architecture:** ResNet-50

---

## 17. License and Dataset Attribution

This project is intended for academic and educational use.

The Brain Tumor MRI Dataset is obtained from Kaggle:

[Brain Tumor MRI Dataset - Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Users should follow the original dataset's license and usage conditions.

---

**Developed as an academic final-year engineering project.**
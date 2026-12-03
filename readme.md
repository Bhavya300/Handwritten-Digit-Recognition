# Handwritten Digit Recognition using Nueral Network

## Overview
This project implements a Handwritten Digit Recognition System using a Neural Network trained on the MNIST dataset. It can recognize handwritten digits (0–9) from test data, imported images, and live webcam captures.

## Technologies Used
- Python
- TensorFlow and Keras
- NumPy
- Matplotlib
- PIL (Pillow)
- OpenCV

## Model Architecture

A simple Artificial Neural Network (ANN) is built using TensorFlow and Keras.

| Layer | Configuration |
|---|---|
| Input Layer | 28 × 28 pixels |
| Flatten Layer | 784 input features |
| Hidden Layer | 128 neurons, ReLU activation |
| Output Layer | 10 neurons, Softmax activation |

**Model Configuration:**
- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Metric: Accuracy
- Training Epochs: 5

## Features

1. **Model Training:** Trains a neural network using the MNIST dataset.
2. **Model Saving and Loading:** Saves the trained model in `.keras` format and loads it for future predictions.
3. **Model Evaluation:** Evaluates the model using the MNIST test dataset.
4. **MNIST Image Prediction:** Predicts digits from the test dataset.
5. **External Image Prediction:** Uses PIL to load and preprocess handwritten digit images.
6. **Live Webcam Prediction:** Uses OpenCV to capture handwritten digits through a webcam and predict them.


## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd Handwritten-Digit-Recognition
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the project

```bash
python index.py
```

## Webcam Instructions

- Run the Python file and allow webcam access.
- A green rectangular region will appear on the camera feed.
- Place a handwritten digit inside the rectangle.
- Press **'s'** to capture the digit and predict it.
- Press **'q'** to exit the webcam.

**Note:** For better predictions, write digits using a thick black marker on white paper.

## Future Improvements

- Improve image preprocessing and digit centering.
- Enhance prediction accuracy for different handwriting styles.
- Add support for recognizing multiple digits in a single image.
- Develop a graphical user interface for easier interaction.

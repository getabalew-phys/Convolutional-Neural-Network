# Convolutional Neural Network from NumPy

This project implements a convolutional neural network (CNN) from basic numerical operations in NumPy and applies it to handwritten-digit classification using the MNIST dataset. The main purpose is to work through the mechanics of a CNN—including convolution, forward propagation, backpropagation, and parameter updates—without relying on a deep-learning framework.

## Model

The implementation in `CNN_2NN.py` consists of:

1. A convolutional layer with ten learnable (3\times3) filters and ReLU activation.
2. A flattening step that passes the feature maps to a fully connected hidden layer with 30 neurons and ReLU activation.
3. An output layer with ten units and softmax probabilities for the digit classes.

The code implements the convolution operation, padding, activation functions, and gradients for the trainable parameters. Training uses mini-batches and iterative parameter updates. It also tracks training and validation loss and accuracy, with plots for examining the learning behavior.

## Data and visualization

The script retrieves MNIST through scikit-learn's OpenML interface, scales the image values, and separates the data into training, validation, and test sets. The repository includes a network-architecture/gradient-formula figure and a separate analysis figure.

## Requirements and execution

Python 3 with NumPy, Matplotlib, and scikit-learn is required. An internet connection may be needed to download MNIST if it is not already cached locally.

```bash
python CNN_2NN.py
```

The script trains the model and displays the training and validation curves.
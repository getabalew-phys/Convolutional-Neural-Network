# Convolutional Neural Network from NumPy

In this project, I implement a convolutional neural network (CNN) using basic numerical operations in NumPy and apply it to handwritten-digit classification with the MNIST dataset. My aim is to work through the mechanics of a CNN—including convolution, forward propagation, backpropagation, and parameter updates—without relying on a deep-learning framework.

## Model

In `CNN_2NN.py`, I implement the following architecture:

1. A convolutional layer with ten learnable (3\times3) filters and ReLU activation.
2. A flattening step that passes the feature maps to a fully connected hidden layer with 30 neurons and ReLU activation.
3. An output layer with ten units and softmax probabilities for the digit classes.

I implement the convolution operation, padding, activation functions, and gradients for the trainable parameters. The training routine uses mini-batches and iterative parameter updates. I also track training and validation loss and accuracy and plot the results to examine the learning behavior.

## Data and visualization

I retrieve the MNIST dataset through scikit-learn's OpenML interface, scale the image values, and separate the data into training, validation, and test sets. I have included a figure illustrating the network architecture and gradient formulas, together with a separate analysis figure.

## Requirements and execution

The project requires Python 3 with NumPy, Matplotlib, and scikit-learn. An internet connection may be needed to download MNIST if it is not already cached locally.

```bash
python CNN_2NN.py
```

Running the script trains the model and displays the training and validation curves.
# Convolutional Neural Network from NumPy

I built this CNN in NumPy to get a better understanding of how the main parts of a convolutional neural network work. The model is trained to classify handwritten digits from the MNIST dataset, without using a deep-learning framework.

## Model

The implementation is in `CNN_2NN.py`. It has:

1. A convolutional layer with ten learnable parameters (3x3 + 1) filters and ReLU activation.
2. A fully connected hidden layer with 30 neurons and ReLU activation.
3. An output layer with ten units and softmax probabilities for the digit classes.

The code covers convolution, padding, forward propagation, backpropagation, and parameter updates. Training uses mini-batches, and the script tracks and plots training and validation loss and accuracy.

## Data and figures

The script downloads MNIST through scikit-learn's OpenML interface, scales the image values, and splits the data into training, validation, and test sets. The repository also includes a figure of the network architecture and gradient formulas, as well as a training analysis figure.

## Requirements and running

Requirements: Python 3, NumPy, Matplotlib, and scikit-learn. An internet connection may be needed to download MNIST if it is not already cached.

```bash
python CNN_2NN.py
```

The script trains the model and displays the training and validation curves.

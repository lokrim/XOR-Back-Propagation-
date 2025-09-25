# Neural Network for XOR using Backpropagation

This repository contains a Python implementation of a simple neural network that learns to solve the classic XOR (exclusive OR) problem using the backpropagation algorithm.

---

## The XOR Problem 🤔

The XOR problem is a classic challenge in the field of neural networks. It is considered a "non-linearly separable" problem, meaning you cannot separate the different outcomes with a single straight line.

The truth table for XOR is:

| Input 1 | Input 2 | Output |
| :-----: | :-----: | :----: |
|    0    |    0    |   **0** |
|    0    |    1    |   **1** |
|    1    |    0    |   **1** |
|    1    |    1    |   **0** |

A simple, single-layer neural network (a perceptron) cannot solve this. It requires a multi-layer network to create a more complex decision boundary. This implementation uses a network with one hidden layer to achieve this.


---

## Network Architecture 🧠

The neural network implemented in this project has the following structure:
* **Input Layer:** 3 neurons (2 for the input values, plus 1 bias unit).
* **Hidden Layer:** 4 neurons with a Sigmoid activation function.
* **Output Layer:** 1 neuron with a Sigmoid activation function.

The learning process is achieved through backpropagation, where the error from the output layer is propagated backward through the network to update the weights (`W1` and `W2`).

---

## Training and Results 📈

The script initializes two sets of weights (`W1` and `W2`) with random values and then trains the network for **10,000 epochs** with a **learning rate of 0.1**.

During training, the script prints the mean absolute error every 1,000 epochs.

### Training Output
The provided output shows the training process:
```
Epoch: 0, Error: 0.11701105875445422
Epoch: 1000, Error: 0.11433742253789246
Epoch: 2000, Error: 0.11289604450157219
Epoch: 3000, Error: 0.11247282175823278
Epoch: 4000, Error: 0.12379174424503071
Epoch: 5000, Error: 0.12867911408628357
Epoch: 6000, Error: 0.1275850285117136
Epoch: 7000, Error: 0.12676296394565376
Epoch: 8000, Error: 0.12632190063738907
Epoch: 9000, Error: 0.1260538389985285
```
**Observation:** The error initially decreases but then begins to rise after epoch 3000. This is a classic sign that the **learning rate is too high**, causing the algorithm to overshoot the optimal weight values. A lower learning rate (e.g., `0.05`) would likely result in a more stable and consistent decrease in error.

### Testing the Model
After training, you can test the model's predictive accuracy by performing a final forward pass with the trained weights and comparing the output to the expected XOR values.

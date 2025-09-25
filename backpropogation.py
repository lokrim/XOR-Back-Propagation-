import numpy as np

def sigmoid(x):
  return 1 / (1 + np.exp(-x))

X = np.array([[1,0,0],
              [1,0,1],
              [1,1,0],
              [1,1,1]])

Tj = np.array([[0],
              [1],
              [1],
              [0]])

np.random.seed(5)
W1 = np.random.random((3,4))
W2 = np.random.random((4,1))

epochs = 10000
learning_rate = 0.05

for epoch in range(epochs):

  # forward pass
  Ij_hidden = np.dot(X,W1)
  Oj_hidden = sigmoid(Ij_hidden)

  Ij_output = np.dot(Oj_hidden,W2)
  Oj_output = sigmoid(Ij_output)

  # backward pass
  Err_output = Oj_output * (1 - Oj_output) * (Tj - Oj_output)
  Err_hidden = Oj_hidden * (1 - Oj_hidden) * np.dot(Err_output, W2.T)

  # update weights
  W2 += learning_rate * np.dot(Oj_hidden.T, Err_output)
  W1 += learning_rate * np.dot(X.T, Err_hidden)

  # display error periodically
  if epoch % 1000 == 0:
    print(f'Epoch: {epoch}, Error: {np.mean(np.abs(Err_output))}')

# Testing the network after training

# Perform a final forward pass with the trained weights
Ij_hidden_test = np.dot(X,W1)
Oj_hidden_test = sigmoid(Ij_hidden_test)

Ij_output_test = np.dot(Oj_hidden_test,W2)
Oj_output_test = sigmoid(Ij_output_test)
print(Oj_output_test)

# Rounding the output probability.
predictions = (Oj_output_test > 0.5).astype(int)

# Display the results
print("Expected Targets (Tj):")
print(Tj.T) # .T transposes it to display horizontally

print("\nModel Predictions:")
print(predictions.T)
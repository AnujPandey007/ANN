import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load Statlog Heart Disease dataset
data = pd.read_csv(
    "https://raw.githubusercontent.com/sharmaroshan/Heart-UCI-Dataset/master/heart.csv"
)

# Separate input features and target
X = data.drop(columns=["target"])
y = data["target"]

# Convert to NumPy arrays
X = X.values
y = y.values.reshape(-1, 1)

# Verify shapes
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)


# Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42)

# Standardize features (fit on train, transform both)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Sigmoid activation (for output layer)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# ReLU activation (for hidden layer)
def relu(z):
    return np.maximum(0, z)

# ReLU derivative
def relu_prime(z):
    return (z > 0).astype(float)

# Replace ReLU with tanh for hidden layer
def tanh(z):
    return np.tanh(z)

def tanh_prime(z):
    return 1 - np.tanh(z)**2

# Binary Cross-Entropy Loss
def compute_loss(y, y_hat):
    m = y.shape[0]
    epsilon = 1e-8
    y_hat = np.clip(y_hat, epsilon, 1 - epsilon)
    return - (1 / m) * np.sum(
        y * np.log(y_hat) + (1 - y) * np.log(1 - y_hat)
    )

# Baseline model parameters (no hidden layer)
n_features = X_train.shape[1]
W = np.random.randn(n_features, 1) * 0.01
b = 0.0

# Forward propagation (no hidden layer)
def forward_no_hidden(X, W, b):
   Z = np.dot(X, W) + b
   A = sigmoid(Z)
   return A, Z

# Backpropagation (no hidden layer)
def backward_no_hidden(X, y, y_hat):
   m = X.shape[0]
   dZ = y_hat - y
   dW = (1 / m) * np.dot(X.T, dZ)
   db = (1 / m) * np.sum(dZ)
   return dW, db

# Train baseline model
learning_rate = 0.5
epochs = 1000

losses_baseline = []

for epoch in range(epochs):
   y_hat, _ = forward_no_hidden(X_train, W, b)
   loss = compute_loss(y_train, y_hat)
   losses_baseline.append(loss)

   dW, db = backward_no_hidden(X_train, y_train, y_hat)
   W -= learning_rate * dW
   b -= learning_rate * db

   #It prints the training loss every 100 epochs, Used only for monitoring progress
   if epoch % 100 == 0:
       print(f"[Baseline] Epoch {epoch} | Loss: {loss:.4f}")

# Baseline predictions
y_train_pred_base = (forward_no_hidden(X_train, W, b)[0] >= 0.5).astype(int)
y_test_pred_base = (forward_no_hidden(X_test, W, b)[0] >= 0.5).astype(int)

# Accuracy function
def compute_accuracy(y_true, y_pred):
   return np.mean(y_true == y_pred)

print("Baseline Training Accuracy:", compute_accuracy(y_train, y_train_pred_base))
print("Baseline Test Accuracy:", compute_accuracy(y_test, y_test_pred_base))

# Hidden layer architecture (REFERENCE-ALIGNED)
# Input → Hidden (3 neurons, ReLU) → Output (Sigmoid)

np.random.seed(42)

input_neurons = X_train.shape[1]
hidden_neurons = 3
output_neurons = 1

# Initialize parameters
W1 = np.random.randn(input_neurons, hidden_neurons) * 0.01
b1 = np.zeros((1, hidden_neurons))
W2 = np.random.randn(hidden_neurons, output_neurons) * 0.01
b2 = np.zeros((1, output_neurons))

# Forward propagation with hidden layer
def forward_hidden(X, W1, b1, W2, b2):
   Z1 = np.dot(X, W1) + b1
   A1 = tanh(Z1)

   Z2 = np.dot(A1, W2) + b2
   A2 = sigmoid(Z2)

   return A2, Z1, A1

# Backpropagation with hidden layer

def backward_hidden(X, y, A2, Z1, A1, W2):
   m = X.shape[0]

   dZ2 = A2 - y
   dW2 = (1 / m) * np.dot(A1.T, dZ2)
   db2 = (1 / m) * np.sum(dZ2, axis=0, keepdims=True)

   dA1 = np.dot(dZ2, W2.T)
   dZ1 = dA1 * tanh_prime(Z1)
   dW1 = (1 / m) * np.dot(X.T, dZ1)
   db1 = (1 / m) * np.sum(dZ1, axis=0, keepdims=True)

   return dW1, db1, dW2, db2

# Training with hidden layer using Batch Gradient Descent

learning_rate = 0.001
epochs = 1000

losses_hidden = []

for epoch in range(epochs):
   A2, Z1, A1 = forward_hidden(X_train, W1, b1, W2, b2)
   loss = compute_loss(y_train, A2)
   losses_hidden.append(loss)

   dW1, db1, dW2, db2 = backward_hidden(X_train, y_train, A2, Z1, A1, W2)

   W1 -= learning_rate * dW1
   b1 -= learning_rate * db1
   W2 -= learning_rate * dW2
   b2 -= learning_rate * db2

   if epoch % 100 == 0:
       print(f"[Hidden-Batch] Epoch {epoch} | Loss: {loss:.4f}")


# Predictions after hidden-layer batch training

y_train_pred_hidden = (forward_hidden(X_train, W1, b1, W2, b2)[0] >= 0.5).astype(int)
y_test_pred_hidden  = (forward_hidden(X_test,  W1, b1, W2, b2)[0] >= 0.5).astype(int)

print("Hidden Layer Training Accuracy (Batch):", compute_accuracy(y_train, y_train_pred_hidden))
print("Hidden Layer Test Accuracy (Batch):", compute_accuracy(y_test, y_test_pred_hidden))

# Re-Initialized Hyper Parameter - Changing thier values(HP Tuning) will change the accuracy
learning_rate = 0.08
epochs = 1000

# Xavier initialization (better for tanh → reduces vanishing gradients)

def xavier_init(fan_in, fan_out):
   return np.random.randn(fan_in, fan_out) * np.sqrt(1 / fan_in)

W1 = xavier_init(input_neurons, hidden_neurons)
b1 = np.zeros((1, hidden_neurons))

W2 = xavier_init(hidden_neurons, output_neurons)
b2 = np.zeros((1, output_neurons))

# Training after Xavier initialization

losses_xavier = []

for epoch in range(epochs):
   A2, Z1, A1 = forward_hidden(X_train, W1, b1, W2, b2)
   loss = compute_loss(y_train, A2)
   losses_xavier.append(loss)

   dW1, db1, dW2, db2 = backward_hidden(X_train, y_train, A2, Z1, A1, W2)

   W1 -= learning_rate * dW1
   b1 -= learning_rate * db1
   W2 -= learning_rate * dW2
   b2 -= learning_rate * db2

   if epoch % 500 == 0:
       print(f"[Hidden-Xavier] Epoch {epoch} | Loss: {loss:.4f}")

# Mini-Batch Gradient Descent (same model, same weights)

batch_size = 32
num_samples = X_train.shape[0]

for epoch in range(epochs):
   indices = np.random.permutation(num_samples)
   X_shuffled = X_train[indices]
   y_shuffled = y_train[indices]

   for start in range(0, num_samples, batch_size):
       end = start + batch_size
       X_batch = X_shuffled[start:end]
       y_batch = y_shuffled[start:end]

       A2, Z1, A1 = forward_hidden(X_batch, W1, b1, W2, b2)
       dW1, db1, dW2, db2 = backward_hidden(X_batch, y_batch, A2, Z1, A1, W2)

       W1 -= learning_rate * dW1
       b1 -= learning_rate * db1
       W2 -= learning_rate * dW2
       b2 -= learning_rate * db2

   if epoch % 500 == 0:
       A2_full, _, _ = forward_hidden(X_train, W1, b1, W2, b2)
       loss = compute_loss(y_train, A2_full)
       print(f"[Hidden-MiniBatch] Epoch {epoch} | Loss: {loss:.4f}")


# Final predictions after mini-batch training

y_train_pred_mb = (forward_hidden(X_train, W1, b1, W2, b2)[0] >= 0.5).astype(int)
y_test_pred_mb  = (forward_hidden(X_test,  W1, b1, W2, b2)[0] >= 0.5).astype(int)

print("Hidden Layer Training Accuracy (Mini-Batch):", compute_accuracy(y_train, y_train_pred_mb))
print("Hidden Layer Test Accuracy (Mini-Batch):", compute_accuracy(y_test, y_test_pred_mb))

# Vanishing Gradient Observation
grad_norm_W1 = []
grad_norm_W2 = []

# Select 10 evenly spaced epochs
check_epochs = np.linspace(0, epochs - 1, 10, dtype=int)

for epoch in check_epochs:

   # Forward pass
   A2, Z1, A1 = forward_hidden(X_train, W1, b1, W2, b2)

   # Backward pass
   dW1, db1, dW2, db2 = backward_hidden(
       X_train, y_train, A2, Z1, A1, W2
   )

   # Gradient norms
   norm_dW1 = np.linalg.norm(dW1)
   norm_dW2 = np.linalg.norm(dW2)

   grad_norm_W1.append(norm_dW1)
   grad_norm_W2.append(norm_dW2)

   print(
       f"[Epoch {epoch}] "
       f"||dW1|| = {norm_dW1:.6f}, "
       f"||dW2|| = {norm_dW2:.6f}"
   )


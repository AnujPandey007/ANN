import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

def relu(x):
    return np.maximum(0, x)

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def tanh(x):
    return np.tanh(x)

def softmax(z):
    # Numerically stable softmax
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


wine = load_wine()

X = wine.data        # shape: (178, 13)
y = wine.target      # 3 classes: 0,1,2

print("Input shape:", X.shape)
print("Target shape:", y.shape)


# Define the number of neurons in each layer
input_neurons = 2
hidden_neurons = 3
output_neurons = 1

print(f"Input Layer Neurons: {input_neurons}")
print(f"Hidden Layer Neurons: {hidden_neurons}")
print(f"Output Layer Neurons: {output_neurons}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("Training samples:", X_train.shape[0])
print("Test samples     :", X_test.shape[0])


input_neurons = 13
hidden_neurons = 8
output_neurons = 3

print("Network Architecture")
print(f"Input  : {input_neurons}")
print(f"Hidden : {hidden_neurons}")
print(f"Output : {output_neurons}")


# Initialize weights and biases
weights_input_hidden = np.random.randn(input_neurons, hidden_neurons)
biases_hidden = np.zeros((1, hidden_neurons))

weights_hidden_output = np.random.randn(hidden_neurons, output_neurons)
biases_output = np.zeros((1, output_neurons))

# Print shapes to verify
print("Shape of weights_input_hidden:", weights_input_hidden.shape)
print("Shape of biases_hidden:", biases_hidden.shape)
print("Shape of weights_hidden_output:", weights_hidden_output.shape)
print("Shape of biases_output:", biases_output.shape)

def forward_propagation(X, W1, b1, W2, b2):
    # Hidden layer
    z1 = np.dot(X, W1) + b1
    a1 = relu(z1)

    # Output layer
    z2 = np.dot(a1, W2) + b2
    a2 = softmax(z2)   # element-wise, for demo

    return z1, a1, z2, a2

sample_index = 0
sample_input = X_train[sample_index].reshape(1, -1)

z1, a1, z2, output = forward_propagation(
    sample_input,
    weights_input_hidden,
    biases_hidden,
    weights_hidden_output,
    biases_output
)

print("\nHidden Layer Output (Before ReLU):")
print(z1)

print("\nHidden Layer Output (After ReLU):")
print(a1)

print("\nOutput Layer (After Softmax):")
print(output)
print("Sum of probabilities:", np.sum(output))

predicted_class = np.argmax(output)
true_class = y_train[sample_index]

print("\nPredicted Class:", predicted_class)
print("True Class     :", true_class)

num_samples = X_train.shape[0]
actual_classes = y_train

# Run forward propagation for all training samples to get predicted classes
_, _, _, probabilities = forward_propagation(
    X_train,
    weights_input_hidden,
    biases_hidden,
    weights_hidden_output,
    biases_output
)
predicted_classes = np.argmax(probabilities, axis=1)

num_samples = X_train.shape[0]
actual_classes = y_train

# Run forward propagation for all training samples to get predicted classes
_, _, _, probabilities = forward_propagation(
    X_train,
    weights_input_hidden,
    biases_hidden,
    weights_hidden_output,
    biases_output
)
predicted_classes = np.argmax(probabilities, axis=1)

plt.figure(figsize=(10, 5))

plt.scatter(range(num_samples), actual_classes,
            label="Actual Class", alpha=0.7)

plt.scatter(range(num_samples), predicted_classes,
            label="Predicted Class", alpha=0.7)

plt.xlabel("Sample Index (Training Data)")
plt.ylabel("Class Label")
plt.title("Actual vs Predicted Classes (Untrained Network – Forward Propagation Only)")
plt.legend()
plt.grid(True)

plt.show()

accuracy = np.mean(np.array(predicted_classes) == np.array(actual_classes))
print("Training accuracy (random weights):", accuracy)

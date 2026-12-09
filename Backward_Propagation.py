import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from Forward_Propagation import forward_propagation


# 1. One-hot encoding
def one_hot_encode(y, num_classes):
    return np.eye(num_classes)[y]


# 2. Cross-entropy loss
def cross_entropy_loss(y_true, y_pred):
    y_pred = np.clip(y_pred, 1e-9, 1 - 1e-9)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


# 3. Backward propagation
def backward_propagation(X, y_true, z1, a1, a2, W2):
    m = X.shape[0]

    # Output layer gradients
    dz2 = (a2 - y_true) / m

    dW2 = np.dot(a1.T, dz2)
    db2 = np.sum(dz2, axis=0, keepdims=True)

    # Hidden layer gradients
    da1 = np.dot(dz2, W2.T)

    # Derivative of ReLU
    dz1 = da1 * (z1 > 0)

    dW1 = np.dot(X.T, dz1)
    db1 = np.sum(dz1, axis=0, keepdims=True)

    return dW1, db1, dW2, db2


# 4. Gradient descent
def update_parameters(W1, b1, W2, b2,
                      dW1, db1, dW2, db2, lr):

    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    return W1, b1, W2, b2


def main():

    # 5. Load dataset
    X, y = load_wine(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Normalize data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)


    # 6. Network architecture
    input_neurons = 13
    hidden_neurons = 8
    output_neurons = 3

    # Initialize weights and biases
    rng = np.random.default_rng(42)

    W1 = rng.standard_normal((input_neurons, hidden_neurons))
    b1 = np.zeros((1, hidden_neurons))

    W2 = rng.standard_normal((hidden_neurons, output_neurons))
    b2 = np.zeros((1, output_neurons))


    # 7. One-hot encode labels
    y_train_one_hot = one_hot_encode(y_train, output_neurons)
    y_test_one_hot = one_hot_encode(y_test, output_neurons)


    # 8. Training
    learning_rate = 0.05
    epochs = 100
    loss_history = []

    for epoch in range(epochs):

        # Forward propagation
        z1, a1, z2, a2 = forward_propagation(
            X_train, W1, b1, W2, b2
        )

        # Calculate loss
        loss = cross_entropy_loss(y_train_one_hot, a2)
        loss_history.append(loss)

        # Backward propagation
        dW1, db1, dW2, db2 = backward_propagation(
            X_train, y_train_one_hot, z1, a1, a2, W2
        )

        # Update weights and biases
        W1, b1, W2, b2 = update_parameters(
            W1, b1, W2, b2,
            dW1, db1, dW2, db2,
            learning_rate
        )

        if epoch % 20 == 0:
            print(f"Epoch {epoch} | Loss = {loss:.4f}")


    # 9. Evaluate trained network
    _, _, _, a2_train = forward_propagation(
        X_train, W1, b1, W2, b2
    )

    _, _, _, a2_test = forward_propagation(
        X_test, W1, b1, W2, b2
    )

    y_train_pred = np.argmax(a2_train, axis=1)
    y_test_pred = np.argmax(a2_test, axis=1)

    train_accuracy = np.mean(y_train_pred == y_train)
    test_accuracy = np.mean(y_test_pred == y_test)

    train_loss = cross_entropy_loss(y_train_one_hot, a2_train)
    test_loss = cross_entropy_loss(y_test_one_hot, a2_test)

    print(f"Train Accuracy: {train_accuracy * 100:.2f}%")
    print(f"Test Accuracy : {test_accuracy * 100:.2f}%")
    print(f"Train Loss: {train_loss:.4f}")
    print(f"Test Loss : {test_loss:.4f}")

    for i in range(5):
        print(f"Sample {i} | True: {y_test[i]} | Pred: {y_test_pred[i]}")


    # 10. Plot training loss
    plt.figure(figsize=(7, 4))
    plt.plot(loss_history)
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Training Loss vs Epoch")
    plt.grid(True)


    # 11. Actual vs predicted classes
    plt.figure(figsize=(10, 5))

    plt.scatter(
        range(len(y_train)), y_train,
        label="Actual Class", alpha=0.7
    )

    plt.scatter(
        range(len(y_train)), y_train_pred,
        label="Predicted Class", alpha=0.7
    )

    plt.xlabel("Sample Index (Training Data)")
    plt.ylabel("Class Label")
    plt.title("Actual vs Predicted Classes (Trained Network)")
    plt.legend()
    plt.grid(True)

    plt.show()


if __name__ == "__main__":
    main()
"""
Day 12 exercise: build a small neural network with NumPy.

Implement this file yourself. The exercise should help you practise:
- neurons
- weights and biases
- input, hidden, and output layers
- forward propagation
- ReLU activation
- loss functions
- gradients and the chain rule
- backpropagation
- gradient descent

Suggested dependencies:
    python -m pip install numpy

Run this file only after all TODO sections are complete:
    python day12/neural_network_exercise.py
"""


# 1. Import the NumPy library.
# You may also need a function to split data, create random values, or print
# progress, but keep NumPy as the main dependency.
import numpy as np



# 2. Define constants for the exercise.
# Choose a random seed for reproducible results.
# Choose a learning rate and a number of training epochs.
# Decide how many neurons the hidden layer should contain.
RANDOM_STATE=47
LEARNING_RATE=0.03
EPOCHS=10
HIDDEN_NEURONS=8

# 3. Create a small binary-classification dataset.
# Use NumPy to create X as input features and y as target labels.
# For example, create two input features so the points can form a simple
# pattern that a hidden layer can learn.
# X should contain one row per sample and y should contain one target per
# sample.
def create_dataset(n_samples=1000):
    rng = np.random.default_rng(RANDOM_STATE)
    X = rng.uniform(-1, 1, size=(n_samples, 2))
    y = ((X[:, 0] * X[:, 1]) < 0).astype(float)
    y = y.reshape(-1, 1)

    return X, y


# 4. Add a helper function to initialize weights and biases.
# The input-to-hidden weights should connect every input to every hidden
# neuron.
# The hidden-to-output weights should connect every hidden neuron to the
# output neuron.
# Initialize biases with zeros.
# Use small random weights and divide them as needed to keep values stable.
# Return the initialized weights and biases.
def initialize_parameters(input_size, hidden_size):
    rng=np.random.default_rng(RANDOM_STATE)
    W1=rng.standard_normal((input_size,hidden_size))*np.sqrt(2/input_size)
    W2 = rng.standard_normal((hidden_size, 1)) * np.sqrt(
        2 / hidden_size
    )

    b1=np.zeros((1,hidden_size))
    b2=np.zeros((1,1))

    return W1,b1,W2,b2

# 5. Implement the sigmoid function for the output neuron.
# It should convert logits into a value between 0 and 1.
# Treat the result as a probability for class 1.
def sigmoid(logits):
    logits=np.asarray(logits,dtype=float)
    probabilities=np.empty_like(logits)
    positive=logits>=0
    probabilities[positive]=(
        1/(1+np.exp(-logits[positive]))
    )
    exp_values=np.exp(logits[~positive])
    probabilities[~positive]=(
        exp_values/(1+exp_values)
    )
    return probabilities


# 6. Implement the ReLU function.
# ReLU should keep positive values unchanged and convert negative values to 0.
def relu(values):
    return np.maximum(0, values)

# 7. Implement the derivative of ReLU.
# It should return 1 where the input is positive and 0 where the input is
# zero or negative.
def relu_derivative(values):
    return (values>0).astype(float)


# 8. Implement forward propagation.
# Perform these matrix operations using NumPy:
#   1. hidden logits = X @ W1 + b1
#   2. hidden activations = ReLU(hidden logits)
#   3. output logit = hidden activations @ W2 + b2
#   4. output probability = sigmoid(output logit)
# Save hidden logits and hidden activations because backpropagation will need
# them.
# Return the probability, hidden activations, and hidden logits.
def forward_propagation(X,W1,b1,W2,b2):
    hidden_logits=X @ W1 + b1
    hidden_activations= relu(hidden_logits)
    output_logits=hidden_activations @ W2 +b2
    probabilities=sigmoid(output_logits)
    return probabilities, hidden_activations, hidden_logits


# 9. Implement binary cross-entropy loss.
# Compare predicted probabilities with target labels.
# Clip probabilities only if necessary to avoid log(0).
# Average the loss over all samples.
def binary_cross_entropy(y_true,y_pred):
    epsilon= 1e-12
    y_pred=np.clip(y_pred,epsilon,1-epsilon)
    loss=-np.mean(
        y_true*np.log(y_pred)+ (1-y_true)*np.log(1-y_pred)
    )
    return loss


# 10. Implement backpropagation.
# Start from the difference between predicted probability and the true label.
# Calculate the gradient for W2 and b2.
# Use the chain rule to send error from the output back to the hidden layer.
# Apply the derivative of ReLU to the hidden logits.
# Calculate the gradients for W1 and b1.
# Divide gradient sums by the number of training examples when using a batch
# average.
# Return all weight and bias gradients.
def backpropagation(X,
    y,
    probabilities,
    hidden_activations,
    hidden_logits,
    W2):
    m=X.shape[0]
    dZ2 = probabilities - y

    dW2 = (hidden_activations.T @ dZ2) / m

    db2 = np.sum(dZ2, axis=0, keepdims=True) / m

    dA1 = dZ2 @ W2.T

    # Apply derivative of ReLU.
    dZ1 = dA1 * relu_derivative(hidden_logits)

    dW1 = (X.T @ dZ1) / m

    db1 = np.sum(dZ1, axis=0, keepdims=True) / m

    return dW1, db1, dW2, db2


# 11. Implement gradient descent updates.
# Subtract learning_rate * gradient from each weight and bias.
# Do not accidentally modify the original data or prediction data.
def update_parameters(
    W1,
    b1,
    W2,
    b2,
    dW1,
    db1,
    dW2,
    db2
):
    W1=W1 -LEARNING_RATE *dW1
    b1=b1-LEARNING_RATE*db1

    W2 = W2 - LEARNING_RATE * dW2
    b2 = b2 - LEARNING_RATE * db2

    return W1, b1, W2, b2


# 12. Implement the training loop.
# Initialize weights and biases.
# Repeat for the configured number of epochs:
#   - run forward propagation on all training samples
#   - calculate binary cross-entropy loss
#   - run backpropagation
#   - update weights and biases with gradient descent
# Print or store the loss periodically so you can observe whether it decreases.
# Return the trained weights and biases.
def train(X_train,y_train):
    input_size = X_train.shape[1]

    W1, b1, W2, b2 = initialize_parameters(
        input_size,
        HIDDEN_NEURONS
    )
    for epoch in range(EPOCHS):

        # Forward propagation.
        probabilities, hidden_activations, hidden_logits = (
            forward_propagation(
                X_train, W1, b1, W2, b2
            )
        )

        # Calculate loss.
        loss = binary_cross_entropy(y_train, probabilities)

        # Backpropagation.
        dW1, db1, dW2, db2 = backpropagation(
            X_train,
            y_train,
            probabilities,
            hidden_activations,
            hidden_logits,
            W2
        )

        # Update weights and biases.
        W1, b1, W2, b2 = update_parameters(
            W1, b1, W2, b2,
            dW1, db1, dW2, db2
        )

        # Print progress periodically.
        if (epoch + 1) % 500 == 0:
            print(
                f"Epoch {epoch + 1}/{EPOCHS} | "
                f"Loss: {loss:.6f}"
            )

    return W1, b1, W2, b2


# 13. Implement prediction.
# Run forward propagation with the trained parameters.
# Convert probabilities to class predictions with a threshold, usually 0.5.
# Return predicted classes.
def predict(X,W1,b1,W2,b2,threshold=0.5):
    probabilities,_,_=forward_propagation(X,W1,b1,W2,b2)
    prediction=(probabilities>=threshold)
    return prediction,probabilities

# 14. Implement accuracy calculation.
# Compare predicted classes with the true labels.
# Return the percentage or fraction of correct predictions.
def calculate_accuracy(y_true,predictions):
    accuracy=np.mean(y_true==predictions)
    return accuracy

# 15. Implement the main entry point.
# Create the dataset.
# Split it into training and testing sets if desired.
# Initialize and train the network.
# Make predictions on the test or training data.
# Print the final loss or accuracy.
# Print a few predicted probabilities beside their true labels.
def main():

    # Create dataset.
    X, y = create_dataset()

    # Shuffle and split into training and testing data.
    rng = np.random.default_rng(RANDOM_STATE)

    indices = rng.permutation(len(X))

    split_index = int(len(X) * 0.8)

    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    X_train = X[train_indices]
    y_train = y[train_indices]

    X_test = X[test_indices]
    y_test = y[test_indices]

    print("Dataset shape:", X.shape)
    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))

    # Train neural network.
    W1, b1, W2, b2 = train(X_train, y_train)

    # Predict on training data.
    train_predictions, train_probabilities = predict(
        X_train, W1, b1, W2, b2
    )

    # Predict on test data.
    test_predictions, test_probabilities = predict(
        X_test, W1, b1, W2, b2
    )

    # Calculate accuracy.
    train_accuracy = calculate_accuracy(
        y_train, train_predictions
    )

    test_accuracy = calculate_accuracy(
        y_test, test_predictions
    )

    # Calculate final loss.
    final_probabilities, _, _ = forward_propagation(
        X_test, W1, b1, W2, b2
    )

    test_loss = binary_cross_entropy(
        y_test, final_probabilities
    )

    print("\n========== FINAL RESULTS ==========")

    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Testing Accuracy: {test_accuracy:.4f}")
    print(f"Testing Loss: {test_loss:.6f}")

    print("\n========== SAMPLE PREDICTIONS ==========")

    for i in range(10):
        print(
            f"Probability: {test_probabilities[i, 0]:.4f} | "
            f"Predicted: {test_predictions[i, 0]} | "
            f"Actual: {int(y_test[i, 0])}"
        )



# 16. Add a guard so main() runs only when this file is executed directly.

if __name__ == "__main__":
    main()

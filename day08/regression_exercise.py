"""
Day 08 exercise: linear and logistic regression from scores to decisions.

Work through the sections in order. Each function is an exercise placeholder:
replace its NotImplementedError with your implementation when you reach it.

Dependencies:
    python -m pip install numpy scikit-learn matplotlib
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


RANDOM_STATE = 42


def make_toy_dataset():
    # 1. Create a small, reproducible binary classification dataset with two
    # features so it can be drawn on a 2D plot. Use make_classification with
    # n_samples=400, n_features=2, n_redundant=0, n_informative=2, and
    # random_state=RANDOM_STATE.
    # Split into train and test data with test_size=0.25, the same random
    # state, and stratify=y. Return X_train, X_test, y_train, y_test.
    x, y= make_classification(n_samples=400, n_features=2, n_redundant=0, n_informative=2, random_state=RANDOM_STATE)
    x_trainval, x_test, y_trainval, y_test= train_test_split(x,y, test_size=0.25, stratify=y, random_state=RANDOM_STATE)

    return x_trainval, x_test, y_trainval, y_test



def compare_linear_and_logistic(X_train, y_train, X_test):
    # 2. Fit LinearRegression and LogisticRegression to the same training data.
    # Compare their outputs on X_test:
    #   - LinearRegression.predict returns unbounded numeric scores.
    #   - LogisticRegression.predict_proba(... )[:, 1] returns class-1
    #     probabilities between 0 and 1.
    # Print a few values from each and explain why linear regression is not
    # naturally a probability model, while logistic regression is.
    # Return the fitted models so you can reuse them in later sections.
    linear_model=LinearRegression()
    logistic_model=LogisticRegression()

    linear_model.fit(X_train, y_train)
    logistic_model.fit(X_train,y_train)

    linear_predictions=linear_model.predict(X_test)
    logistic_probabilities=logistic_model.predict_proba(X_test)[:,1]

    print("Linear Regression predictions:")
    print(linear_predictions[:10])

    print("\nLogistic Regression probabilities:")
    print(logistic_probabilities[:10])

    return linear_model, logistic_model


def sigmoid(logits):
    # 3. Convert each logit z into a value between 0 and 1:
    #       sigmoid(z) = 1 / (1 + exp(-z))
    # Use NumPy so this works with a scalar or an array. Consider numerical
    # stability for very large positive or negative logits.
    logits=np.array(logits)
    result= np.empty_like(logits, dtype=float)
    positive= logits>=0
    result[positive]=1/(1+np.exp(-logits[positive]))

    exp_logits= np.exp(logits[~positive])
    result[~positive]=exp_logits/(1+exp_logits)

    return result.item() if result.ndim==0 else result



def calculate_logits(X, weights, bias):
    # 4. Calculate the raw model score for every row:
    #       logits = X @ weights + bias
    # These scores are not probabilities; they can be any real number.
    logits= X @ weights + bias
    return logits


def calculate_probabilities(logits):
    # Apply your sigmoid function to convert logits to class-1 probabilities.
    return sigmoid(logits)


def plot_decision_boundary(X, y, weights, bias):
    # 5. Plot the two input features, using color to distinguish class 0 and 1.
    # For the usual 0.5 probability threshold, the boundary is where logit=0:
    #       weights[0] * x1 + weights[1] * x2 + bias = 0
    # Draw that line on the same plot and label the axes and classes. Consider
    # what happens if weights[1] is zero.

    plt.figure(figsize=(8, 6))

    plt.scatter(
        X[:, 0],
        X[:, 1],
        c=y,
        cmap="bwr",
        edgecolors="black",
        alpha=0.7
    )

    if weights[1] != 0:

        x_values = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)

        y_values = (
            -weights[0] * x_values - bias
        ) / weights[1]

        plt.plot(x_values, y_values, color="black", label="Decision Boundary")

    else:
        # Vertical boundary when the second weight is zero
        x_boundary = -bias / weights[0]

        plt.axvline(x_boundary, color="black", label="Decision Boundary")

    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title("Logistic Regression Decision Boundary")
    plt.legend()
    plt.show()
    


def binary_cross_entropy(y_true, probabilities):
    # 6. Compute the mean binary cross-entropy:
    #       -mean(y*log(p) + (1-y)*log(1-p))
    # Clip probabilities slightly away from 0 and 1 before taking logarithms
    # so the calculation stays finite. Lower loss means better probability
    # estimates, not necessarily better accuracy at every threshold.
    epsilon = 1e-15

    probabilities= np.clip(
        probabilities,epsilon,1-epsilon
    )

    loss=-np.mean(
        y_true * np.log(probabilities)
        + (1+y_true)* np.log(1-probabilities)
    )

    return loss


def gradient_descent_step(X, y, weights, bias, learning_rate):
    # 7. Make one gradient-descent update for logistic regression:
    #   1) calculate logits and probabilities;
    #   2) calculate errors = probabilities - y;
    #   3) calculate grad_w = X.T @ errors / number_of_rows;
    #      and grad_b = mean(errors);
    #   4) subtract learning_rate * each gradient from its parameter.
    # Return the updated weights and bias. The gradient points uphill, so
    # subtracting it moves toward lower loss. Try several learning rates and
    # print the loss before and after each update to build intuition.
    #raise NotImplementedError("Complete section 7: make one gradient update.")
    logits= calculate_logits(X, weights, bias)
    probabilities= calculate_probabilities(logits)
    errors=probabilities-y
    number_of_rows=X.shape[0]
    grad_w=X.T @ errors/number_of_rows
    grad_b=np.mean(errors)
    weights=weights-learning_rate*grad_w
    bias=bias-learning_rate*grad_b

    return weights, bias

def compare_regularization_with_C(X_train, y_train):
    # 8. Compare L1 and L2 logistic regression with a few C values, for example
    # [0.01, 0.1, 1, 10]. C is inverse regularization strength: a smaller C
    # applies stronger regularization.
    # For each penalty, use a Pipeline containing StandardScaler and
    # LogisticRegression(solver="saga", max_iter=5000, C=C). Use 5-fold
    # StratifiedKFold cross-validation on the training data and report the
    # mean and standard deviation of accuracy. Keep scaling inside the
    # Pipeline to avoid fitting the scaler on validation folds.
    # Compare coefficient sizes/zero coefficients as well as scores:
    # L1 can drive coefficients to zero; L2 tends to shrink them.
    # Do not use the test set to choose C or the penalty.
    #raise NotImplementedError("Complete section 8: compare L1, L2, and C.")

    C_values = [0.01, 0.1, 1, 10]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    results = {}

    for penalty in ["l1", "l2"]:

        for C in C_values:

            pipeline = Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    l1_ratio=1.0 if penalty=="l1" else 0.0,
                    solver="saga",
                    max_iter=5000,
                    C=C,
                    random_state=RANDOM_STATE
                ))
            ])

            scores = cross_val_score(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring="accuracy"
            )

            pipeline.fit(X_train, y_train)

            coefficients = pipeline.named_steps["model"].coef_

            zero_count = np.sum(np.isclose(coefficients, 0))

            coefficient_size = np.linalg.norm(coefficients)

            results[(penalty, C)] = {
                "mean_accuracy": scores.mean(),
                "std_accuracy": scores.std(),
                "coefficient_size": coefficient_size,
                "zero_coefficients": zero_count
            }

            print(
                f"Penalty: {penalty}, C: {C}, "
                f"Accuracy: {scores.mean():.4f} "
                f"+/- {scores.std():.4f}, "
                f"Coefficient norm: {coefficient_size:.4f}, "
                f"Zero coefficients: {zero_count}"
            )

    return results

if __name__ == "__main__":
    # Implement one section at a time, then call that section's function here
    # with the data and parameters it needs. Keep the test split out of model
    # selection; use it only for a final evaluation after you finish training.
    print("Day 08 exercise scaffold: implement and run one section at a time.")

    # Section 1
    X_train, X_test, y_train, y_test = make_toy_dataset()

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    # Section 2
    linear_model, logistic_model = compare_linear_and_logistic(
        X_train, y_train, X_test
    )

    # Section 3
    print("\nSigmoid:", sigmoid(np.array([-2, 0, 2])))

    # Section 4
    weights = np.array([0.5, 0.8])
    bias = -0.5

    logits = calculate_logits(X_test, weights, bias)
    probabilities = calculate_probabilities(logits)

    print("\nLogits:", logits[:5])
    print("Probabilities:", probabilities[:5])

    # Section 5
    plot_decision_boundary(X_train, y_train, weights, bias)

    # Section 6
    loss = binary_cross_entropy(y_test, probabilities)
    print("\nBinary Cross Entropy:", loss)

    # Section 7
    updated_weights, updated_bias = gradient_descent_step(
        X_train, y_train,
        np.zeros(X_train.shape[1]),
        0.0,
        0.01
    )

    print("\nUpdated weights:", updated_weights)
    print("Updated bias:", updated_bias)

    # Section 8
    regularization_results = compare_regularization_with_C(
        X_train, y_train
    )
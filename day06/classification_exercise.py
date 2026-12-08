"""
Day 06 exercise: classification, model selection, and generalization.

Work through the TODOs in order. This file is intentionally an exercise
scaffold; the implementation is yours.

Dependencies (install in your project environment if needed):
    python -m pip install scikit-learn matplotlib
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    learning_curve,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier
import matplotlib.pyplot as plt

import day06.regularization_exercise


RANDOM_STATE = 42


def main():
    # 1. Load a classification dataset
    # Use load_breast_cancer() from sklearn.datasets.
    # Store its feature matrix in X and labels in y. Also keep the dataset
    # object so you can use feature_names and target_names in your analysis.
    # Print X's shape, the class names, and the number of examples in each
    # class. This dataset is built into scikit-learn; no download is needed.
    #
    # TODO: load the dataset and inspect it.
    dataset=load_breast_cancer()
    X=dataset.data
    y=dataset.target
    print(f"Feature matrix shape: {X.shape}")
    print(f"Class names: {dataset.target_names}")
    print(f"Examples in each class: {dict(zip(dataset.target_names,[sum(y==i) for i in range(len(dataset.target_names))]))}")

    # 2. Make train, validation, and test splits
    # Create a 60/20/20 split. One way is to set aside 20% for the test set,
    # then split 25% of the remaining data into validation.
    # Use random_state=RANDOM_STATE and stratify=y (or the matching subset)
    # in both calls so each split keeps a similar class balance.
    # Keep the test data untouched until final evaluation.
    #
    # TODO: create X_train, X_val, X_test, y_train, y_val, and y_test.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_val
    )

    # 3. Compare decision trees with different max_depth values
    # Try a range such as [1, 2, 3, 5, 10, None]. For each depth:
    #   - create a DecisionTreeClassifier with random_state=RANDOM_STATE
    #   - fit it using only the training split
    #   - calculate accuracy on both the training and validation splits
    # Save the depth and both accuracy values so you can compare them.
    #
    # TODO: train and evaluate each depth.
    depths=[1, 2, 3, 5, 10, None]
    train_accuracies = []
    val_accuracies = []

    for depth in depths:
        clf=DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        train_acc=clf.score(X_train, y_train)
        val_acc=clf.score(X_val, y_val)
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        print(f"Depth: {depth}, Training accuracy: {train_acc:.4f}, Validation accuracy: {val_acc:.4f}")


    # 4. Plot the depth comparison and diagnose fit
    # Plot training accuracy and validation accuracy against max_depth.
    # Label both axes, add a legend, and give the plot a descriptive title.
    # Use your measurements to identify:
    #   - underfitting: training and validation scores are both poor
    #   - overfitting: training score is much higher than validation score
    #   - a better-balanced depth: strong validation score with a smaller gap
    # Explain how the bias-variance tradeoff changes as tree depth increases.
    #
    # TODO: make the plot and write down your interpretation.
    plt.figure(figsize=(8,6))
    plt.plot(depths, train_accuracies, label='Training Accuracy', marker='o')
    plt.plot(depths, val_accuracies, label='Validation Accuracy', marker='o')
    plt.xlabel('Max Depth')
    plt.ylabel('Accuracy')
    plt.title('Decision Tree Accuracy vs Max Depth')
    plt.legend()
    plt.grid()
    plt.show()


    # 5. Use cross-validation for model selection
    # Set up StratifiedKFold with 5 folds, shuffling enabled, and
    # random_state=RANDOM_STATE. Use cross_val_score to compare the same tree
    # depths on the training data only. Report the mean and standard deviation
    # of the fold accuracies for each depth.
    # Cross-validation helps use the training data more reliably; it does not
    # replace the final test evaluation.
    #
    # TODO: run and summarize cross-validation for the candidate depths.
    sff=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for depth in depths:
        clf=DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE)
        scores=cross_val_score(clf, X_train, y_train, cv=sff, scoring='accuracy')
        print(f"Depth: {depth}, CV Mean Accuracy: {scores.mean():.4f}, Std Dev: {scores.std():.4f}")

    # 6. Plot learning curves
    # Use sklearn.model_selection.learning_curve with a decision tree and
    # StratifiedKFold. Use the training data only, scoring="accuracy", and
    # several increasing train_sizes (for example 10%, 30%, 50%, 70%, 100%).
    # Plot mean training accuracy and mean cross-validation accuracy against
    # the number of training examples. Add labels, a legend, and a title.
    # Interpret whether more data might help and whether the two curves show
    # high bias or high variance.
    #
    # TODO: calculate and plot the learning curves.
    train_sizes, train_scores, val_scores = learning_curve(
        DecisionTreeClassifier(max_depth=None, random_state=RANDOM_STATE),
        X_train,
        y_train,
        cv=sff,
        scoring='accuracy',
        train_sizes=[0.1, 0.3, 0.5, 0.7, 1.0],
    )

    plt.figure(figsize=(8,6))
    plt.plot(train_sizes, train_scores.mean(axis=1), label='Training Accuracy', marker='o')
    plt.plot(train_sizes, val_scores.mean(axis=1), label='Cross-Validation Accuracy', marker='o')
    plt.xlabel('Number of Training Examples')
    plt.ylabel('Accuracy')
    plt.title('Learning Curves for Decision Tree')
    plt.legend()
    plt.grid()
    plt.show()

    # 7. Select and evaluate one final decision tree
    # Select a max_depth using validation results (or your cross-validation
    # results). Refit that model using the combined training and validation
    # data, then evaluate it on the test set exactly once.
    # Report the final test accuracy and compare it with your earlier
    # validation estimate. Do not select or tune a model based on test results.
    #
    # TODO: refit the selected model and evaluate the held-out test set.

    max_depth_selected = 3  
    final_clf = DecisionTreeClassifier(max_depth=max_depth_selected, random_state=RANDOM_STATE)
    final_clf.fit(X_train_val, y_train_val)
    test_accuracy = final_clf.score(X_test, y_test)
    print(f"Final model test accuracy (max_depth={max_depth_selected}): {test_accuracy:.4f}")


    day06.regularization_exercise.compare_regularization(X_train, y_train)

if __name__ == "__main__":
    main()

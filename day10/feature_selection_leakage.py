"""
Day 10 exercise: data leakage and feature selection.

Implement the TODOs in order. The first experiment intentionally leaks test
labels during feature selection; the second keeps selection inside a pipeline
so it is fitted only on training data.

Dependencies:
    python -m pip install scikit-learn
"""

from sklearn.datasets import load_breast_cancer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


RANDOM_STATE = 42
TEST_SIZE = 0.25
N_FEATURES = 3


def load_dataset():
    # 1. Load the built-in breast cancer classification dataset.
    # Return its feature matrix X and target labels y.
    # This dataset is included with scikit-learn; no download is needed.
    #raise NotImplementedError("Complete section 1: load the dataset.")
    dataset= load_breast_cancer()
    X=dataset.data
    y=dataset.target

    return X,y


def evaluate_with_leaked_feature_selection(X, y):
    # 2. Demonstrate the incorrect approach:
    #   - Fit SelectKBest(score_func=f_classif, k=N_FEATURES) on all of X and y.
    #   - Transform all of X with the fitted selector.
    #   - Split the selected features and y into train/test sets using
    #     test_size=TEST_SIZE, stratify=y, and random_state=RANDOM_STATE.
    #   - Fit LogisticRegression(max_iter=2000) on the training portion.
    #   - Evaluate accuracy on the test portion and return the score.
    #
    # This leaks information because feature selection used y from the test
    # portion before the split. The classifier did not train on test rows, but
    # the test labels already influenced which features were kept.
    # Record this accuracy as the "leaked" result.
    # raise NotImplementedError(
    #     "Complete section 2: measure the intentionally leaked approach."
    # )
    selector=SelectKBest(score_func=f_classif,k=N_FEATURES)
    X_selected=selector.fit_transform(X,y)
    X_train, X_test, y_train, y_test=train_test_split(X_selected,y,test_size=TEST_SIZE,stratify=y,random_state=RANDOM_STATE)
    model=LogisticRegression(max_iter=2000)
    model.fit(X_train,y_train)

    accuracy=model.score(X_test,y_test)
    return accuracy

    


def evaluate_with_training_only_feature_selection(X, y):
    # 3. Split the raw X and y into train/test sets first using the same
    #    test_size, stratify, and random_state as section 2.
    # 4. Build a Pipeline with these ordered steps:
    #      ("feature_selection", SelectKBest(score_func=f_classif, k=N_FEATURES))
    #      ("classifier", LogisticRegression(max_iter=2000))
    # 5. Fit the pipeline on training data only, then evaluate its accuracy on
    #    the held-out test data. Return the score and keep the test data out of
    #    all fitting and selection.
    #
    # The pipeline fits SelectKBest only when fit() is called on training data.
    # Record this accuracy as the "pipeline" result.
    # raise NotImplementedError(
    #     "Complete sections 3-5: use a training-only selection pipeline."
    # )
    X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE,stratify=y)
    pipeline=Pipeline([
        ("feature_selection",
         SelectKBest(score_func=f_classif,k=N_FEATURES)),
         ("classifier",
          LogisticRegression(max_iter=2000))
    ])
    model=pipeline.fit(X_train,y_train)
    accuracy=model.score(X_test,y_test)

    return accuracy



def main():
    # 6. Run both experiments and print their test accuracies side by side.
    #    Calculate and print the difference between the two scores.
    # 7. Explain the result: leakage can make evaluation optimistic, but it
    #    does not guarantee a higher score on every dataset or split. The
    #    pipeline result is the trustworthy estimate because test labels did
    #    not influence feature selection or model fitting.
    #
    # Also reflect on these leakage types:
    #   - Train/test contamination: test information influences model choices.
    #   - Preprocessing leakage: fit transformations on training data only.
    #   - Target leakage: a feature contains information unavailable at
    #     prediction time or directly encodes the target.
    #   - Temporal leakage: use only information available before the
    #     prediction time; respect chronological ordering when splitting.
    #   - Duplicate-record leakage: keep duplicates or related records from
    #     crossing the train/test boundary.
    #   - Feature-selection leakage: choose features using training data only.
    #   - Pipelines help by fitting preprocessing and selection steps as part
    #     of model training, including separately within cross-validation folds.
    X, y = load_dataset()
    leaked_accuracy = evaluate_with_leaked_feature_selection(X, y)
    pipeline_accuracy = evaluate_with_training_only_feature_selection(X, y)
    print(f"Leaked feature-selection accuracy: {leaked_accuracy:.4f}")
    print(f"Training-only pipeline accuracy: {pipeline_accuracy:.4f}")
    print(f"Score difference: {leaked_accuracy - pipeline_accuracy:+.4f}")

    print("\nExplanation:")
    print(
        "The leaked approach selects features using all labels, "
        "including test labels."
    )
    print(
        "The pipeline selects features using only training labels, "
        "so its test accuracy is a more trustworthy estimate."
    )
    print(
        "Data leakage can make evaluation optimistic, but it does not "
        "guarantee a higher score in every experiment."
    )


if __name__ == "__main__":
    main()

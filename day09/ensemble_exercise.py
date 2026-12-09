"""
Day 09 exercise: decision trees, bagging, and boosting.

Work through the numbered TODOs in order. The functions are intentionally
unfinished so you can implement each concept yourself.

Dependencies:
    python -m pip install scikit-learn lightgbm
"""

from time import perf_counter

from lightgbm import LGBMClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.base import clone


RANDOM_STATE = 42


def load_and_split_data():
    # 1. Load the built-in breast cancer dataset. It is a binary classification
    # dataset and does not need to be downloaded.
    # Split the features and labels into train, validation, and test sets:
    #   - first set aside 20% for the test set;
    #   - then set aside 25% of the remaining data for validation.
    # Use stratify=y and random_state=RANDOM_STATE in both splits.
    # Return X_train, X_val, X_test, y_train, y_val, y_test. Use validation
    # data for model/parameter comparisons; leave test data untouched until
    # the final comparison.
    dataset= load_breast_cancer()
    X= dataset.data
    y=dataset.target

    X_trainval, X_test, y_trainval, y_test= train_test_split(X, y, test_size=0.20,stratify=y,random_state=RANDOM_STATE)

    X_train, X_val, y_train, y_val= train_test_split(X_trainval, y_trainval, train_size=0.25,stratify=y_trainval,random_state=RANDOM_STATE)

    return X_train, X_val, X_test, y_train, y_val, y_test


    


def fit_and_evaluate(model, X_train, y_train, X_eval, y_eval):
    # 2. Measure a model on one consistent split:
    #   - use perf_counter() around model.fit(X_train, y_train) to time training;
    #   - separately time model.predict(X_eval) to measure prediction time;
    #   - calculate precision, recall, and F1 using y_eval and the predictions.
    # Return the fitted model and a results dictionary containing the three
    # timings/scores. Set zero_division=0 for the classification metrics.
    # To diagnose overfitting, also compare scores on training data with scores
    # on validation data. Do not include data preparation in model timings.
    #raise NotImplementedError("Complete section 2: time and evaluate a model.")
    start=perf_counter()
    model.fit(X_train,y_train)
    training_time=perf_counter()-start

    start=perf_counter()
    predictions=model.predict(X_eval)
    prediction_time=perf_counter()-start

    precision=precision_score(y_eval,predictions,zero_division=0)
    recall=recall_score(y_eval,predictions,zero_division=0)
    f1=f1_score(y_eval,predictions,zero_division=0)

    train_predictions=model.predict(X_train)
    train_f1 = f1_score(
        y_train, train_predictions, zero_division=0
    )

    train_precision = precision_score(
        y_train, train_predictions, zero_division=0
    )

    train_recall = recall_score(
        y_train, train_predictions, zero_division=0
    )

    results={
        "training_time":training_time,
        "prediction_time":prediction_time,
        "precision":precision,
        "recall":recall,
        "f1":f1,
        "train_precision": train_precision,
        "train_recall": train_recall,
        "train_f1": train_f1
    }

    return(model,results)




def compare_decision_tree_and_random_forest(X_train, y_train, X_val, y_val):
    # 3. Start with a DecisionTreeClassifier and a RandomForestClassifier.
    # Fit and evaluate each with fit_and_evaluate().
    # A decision tree learns a sequence of feature-based splits and can
    # overfit when it is allowed to grow without constraints. Try max_depth
    # and max_leaf_nodes to limit tree complexity.
    # A random forest uses bagging: it trains many trees on bootstrap samples
    # and combines their predictions. Feature subsampling decorrelates trees,
    # which often reduces variance compared with one deep tree.
    # Compare validation scores and train/validation gaps. Keep the test split
    # out of this comparison.
    #raise NotImplementedError("Complete section 3: compare a tree and a forest.")
    models={
        "Decision Tree Default": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Decision Tree - Depth 5": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "Decision Tree - Leaf Limit": DecisionTreeClassifier(max_leaf_nodes=15, random_state=RANDOM_STATE),
        "Random Forest Default": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE,n_jobs=-1),
        "Random Forest - Depth 5": RandomForestClassifier(n_estimators=100,max_depth=5,random_state=RANDOM_STATE,n_jobs=-1)
    }

    results={}

    for name, model in models.items():
        fitted_models, metrics=fit_and_evaluate(model,X_train,y_train,X_val,y_val)

        results[name]=metrics

        print(f"\n{name}")
        print("-" * 40)

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    return results


def compare_gradient_boosting_settings(X_train, y_train, X_val, y_val):
    # 4. Compare several GradientBoostingClassifier settings. Vary:
    #   - n_estimators: number of trees added sequentially;
    #   - learning_rate: how strongly each new tree contributes;
    #   - max_depth and/or max_leaf_nodes: complexity of each tree.
    # Use validation results to compare configurations, not the test set.
    # Gradient boosting builds trees sequentially. In gradient boosting, each
    # new tree fits the negative gradient of the loss (often described
    # intuitively as correcting the current ensemble's errors). This differs
    # from bagging, where trees are trained independently.
    # A smaller learning_rate usually needs more estimators. Track both
    # training and validation scores: too many trees or overly complex trees
    # can overfit, and a very small learning rate is not a guarantee against it.
    #raise NotImplementedError("Complete section 4: explore boosting settings.")
    configurations=[
        {
            "name":"Small ensemble",
            "n_estimators":50,
            "learning_rate":0.1,
            "max_depth":2
        },
        {
            "name": "Medium Ensemble",
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 2
        },
        {
            "name": "Large Ensemble",
            "n_estimators": 200,
            "learning_rate": 0.05,
            "max_depth": 2
        },
        {
            "name": "Complex Trees",
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 4
        }
    ]

    results={}

    for config in configurations:

        name=config["name"]
        model= GradientBoostingClassifier(
            n_estimators=config["n_estimators"],
            learning_rate=config["learning_rate"],
            max_depth=config["max_depth"],
            random_state=RANDOM_STATE
        )

        fitted_model, metrics= fit_and_evaluate(
            model,X_train, y_train,X_val, y_val
        )

        results[name]=metrics

        print(f"\n{name}")
        print("-" * 40)

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

    return results
def fit_and_evaluate(model, X_train, y_train, X_eval, y_eval):

    start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start

    start = perf_counter()
    predictions = model.predict(X_eval)
    prediction_time = perf_counter() - start

    precision = precision_score(
        y_eval, predictions, pos_label=0, zero_division=0
    )

    recall = recall_score(
        y_eval, predictions, pos_label=0, zero_division=0
    )

    f1 = f1_score(
        y_eval, predictions, pos_label=0, zero_division=0
    )

    train_predictions = model.predict(X_train)

    train_f1 = f1_score(
        y_train, train_predictions, pos_label=0, zero_division=0
    )

    train_precision = precision_score(
        y_train, train_predictions, pos_label=0, zero_division=0
    )

    train_recall = recall_score(
        y_train, train_predictions, pos_label=0, zero_division=0
    )

    results = {
        "training_time": training_time,
        "prediction_time": prediction_time,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "train_precision": train_precision,
        "train_recall": train_recall,
        "train_f1": train_f1
    }

    return model, results

def compare_classifiers(X_train, y_train, X_val, y_val, X_test, y_test):
    # 5. Compare Logistic Regression, Random Forest, Gradient Boosting, and
    # LightGBM on the same training and validation data.
    # Suggested estimators:
    #   - Pipeline([("scaler", StandardScaler()),
    #               ("model", LogisticRegression(max_iter=2000))])
    #   - RandomForestClassifier(random_state=RANDOM_STATE)
    #   - GradientBoostingClassifier(random_state=RANDOM_STATE)
    #   - LGBMClassifier(random_state=RANDOM_STATE, verbosity=-1)
    # Scaling belongs in the Logistic Regression pipeline so it is fitted only
    # on training data. Use fit_and_evaluate() for every model and collect
    # validation precision, recall, F1, training time, and prediction time in
    # a comparable results table. Explain that timings depend on hardware,
    # thread settings, dataset size, and model parameters.
    # After selecting settings using validation data, compare the selected
    # models on the held-out test data once.
    #raise NotImplementedError("Complete section 5: compare all classifiers.")

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000))
        ]),

        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=RANDOM_STATE
        ),

        "LightGBM": LGBMClassifier(
            random_state=RANDOM_STATE,
            verbosity=-1,
            n_jobs=-1
        )
    }

    validation_results = {}
    fitted_models = {}

    print("\n========== VALIDATION RESULTS ==========")

    for name, model in models.items():

        fitted_model, metrics = fit_and_evaluate(
            model,
            X_train,
            y_train,
            X_val,
            y_val
        )

        validation_results[name] = metrics
        fitted_models[name] = fitted_model

        print(f"\n{name}")
        print("-" * 40)

        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1: {metrics['f1']:.4f}")
        print(f"Training time: {metrics['training_time']:.4f}s")
        print(f"Prediction time: {metrics['prediction_time']:.6f}s")

    # Select the model with the highest validation F1
    best_name = max(
        validation_results,
        key=lambda name: validation_results[name]["f1"]
    )

    print("\nBest model based on validation F1:", best_name)

    # Refit the selected model using training + validation data
    import numpy as np

    X_train_full = np.concatenate([X_train, X_val], axis=0)
    y_train_full = np.concatenate([y_train, y_val], axis=0)

    final_model = clone(models[best_name])

    final_model.fit(X_train_full, y_train_full)

    # Evaluate on the untouched test set exactly once
    test_predictions = final_model.predict(X_test)

    test_results = {
        "precision": precision_score(
            y_test, test_predictions, pos_label=0, zero_division=0
        ),
        "recall": recall_score(
            y_test, test_predictions, pos_label=0, zero_division=0
        ),
        "f1": f1_score(
            y_test, test_predictions, pos_label=0, zero_division=0
        )
    }

    print("\n========== FINAL TEST RESULTS ==========")
    print("Selected model:", best_name)

    for metric, value in test_results.items():
        print(f"{metric}: {value:.4f}")

    return validation_results, best_name, final_model, test_results


def main():
    # Implement the functions above in order. Once each function is ready, run
    # the exercise and use the printed validation results to guide the next
    # comparison. Only use the test set for the final evaluation.
    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_and_split_data()
    )

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    print("\n========== DECISION TREE & RANDOM FOREST ==========")
    compare_decision_tree_and_random_forest(
        X_train, y_train, X_val, y_val
    )

    print("\n========== GRADIENT BOOSTING ==========")
    compare_gradient_boosting_settings(
        X_train, y_train, X_val, y_val
    )

    print("\n========== CLASSIFIER COMPARISON ==========")
    compare_classifiers(
        X_train, y_train,
        X_val, y_val,
        X_test, y_test
    )




if __name__ == "__main__":
    main()

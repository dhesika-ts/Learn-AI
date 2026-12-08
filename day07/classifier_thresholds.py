"""Day 07 exercise: classification metrics and business-aware threshold tuning."""


# TODO 1: Create a reproducible, imbalanced binary classification dataset to
# represent support tickets. Use class 1 for a critical ticket and class 0 for
# a normal ticket. This is simulated data, not a real ticket dataset.
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    confusion_matrix,
    precision_score,
    recall_score,
    accuracy_score,
    f1_score
)
import matplotlib.pyplot as plt

RANDOM_STATE=47
FN_COST = 5000
FP_COST = 200

THRESHOLDS = [0.3, 0.5, 0.7]

def calculate_metrics(y_true, probabilities, threshold):
    predictions= (probabilities>=threshold).astype(int)

    tp,fn,fp,tn= confusion_matrix(y_true,predictions,labels=[0,1]).ravel()

    precision= precision_score(y_true,predictions,zero_division=0)
    recall= recall_score(y_true, predictions, zero_division=0)
    accuracy= accuracy_score(y_true, predictions)
    f1= f1_score(y_true, predictions, zero_division=0)

    cost= (fn * FN_COST) + (fp * FP_COST)

    return {
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1,
        "business_cost": cost
    }

def main():
    x, y = make_classification(
        n_samples=10000,
        n_features=20,
        n_informative=2,
        n_redundant=10,
        n_clusters_per_class=1,
        weights=[0.9, 0.1],  # Imbalanced classes: 90% normal, 10% critical
        flip_y=0,
        random_state=RANDOM_STATE)

    
    print("Dataset shape:", x.shape)
    print("Normal tickets:", (y == 0).sum())
    print("Critical tickets:", (y == 1).sum())

# TODO 2: Split the data into training, validation, and test sets. Use
# stratification so each split keeps a similar class balance. Keep the test set
# untouched while training the model and choosing a threshold.

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.2, stratify=y_train_val, random_state=RANDOM_STATE)

# TODO 3: Build and train a classifier. If scaling is needed, put it in a
# pipeline with the model so preprocessing is fitted only on training data.
# Generate critical-ticket probabilities for the validation set.
    classification_pipeline= Pipeline([
        ('scaler', StandardScaler()),
        ('clsr', LogisticRegression(
            random_state=RANDOM_STATE,
            max_iter=1000
        ))
    ])

    classification_pipeline.fit(X_train,y_train)

    val_probabilities= classification_pipeline.predict_proba(X_val)[:,1]
# TODO 4: On the validation set, report ROC AUC and average precision
# (sklearn's average_precision_score). Plot ROC and precision-recall curves.
# Average precision is a useful PR summary, especially with imbalanced classes.
    roc_auc= roc_auc_score(y_val, val_probabilities)

    avg_precision= average_precision_score(y_val, val_probabilities) 


    print("\nVALIDATION METRICS")
    print("ROC AUC:", round(roc_auc, 4))
    print("Average Precision:", round(avg_precision, 4))

    fpr, tpr, _=roc_curve(y_val, val_probabilities)


    precision_curve, recall_curve, _= precision_recall_curve(y_val, val_probabilities)


    fig, axes = plt.subplots(1,2 ,figsize=(12, 5))

    axes[0].plot(fpr, tpr, label= f"ROC AUC:{roc_auc:.3f}")
    axes[0].plot([0,1],[0,1],linestyle="--")
    axes[0].set_title("ROC AUC")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[0].legend()

    axes[1].plot(
        recall_curve,
        precision_curve,
        label=f"AP = {avg_precision:.3f}"
    )
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    plt.tight_layout()
    plt.show()

    

# TODO 5: For each probability threshold (0.3, 0.5, and 0.7), turn validation
# probabilities into class predictions and report:
#   - confusion matrix, with TN, FP, FN, and TP identified
#   - precision, recall, accuracy, and F1 score
#   - business cost = FN * 5000 + FP * 200
# A false negative is a missed critical ticket ($5,000); a false positive is
# incorrectly escalating a normal ticket ($200).

    results=[]
    for threshold in THRESHOLDS:

        metrics= calculate_metrics(y_val, val_probabilities, threshold)
        results.append({
            "threshold": threshold,
            **metrics
        })

        print(f"\nThreshold: {threshold}")
        print(metrics)


# TODO 6: Choose the threshold with the lowest validation-set business cost.
# Do not choose the threshold using test-set results.

    best_result= min(
        results,
        key=lambda results: results["business_cost"]
    )

    best_threshold= best_result["threshold"]

    print("\nBest threshold:", best_threshold)
    print("Lowest validation cost:",best_result["business_cost"])

# TODO 7: Show a few example ticket probabilities and the predicted decision
# at thresholds 0.3, 0.5, and 0.7. Explain how changing the threshold affects
# false positives and false negatives.

    for i in range(10):

        probability= val_probabilities[i]
        print(f"Ticket No: {i}, probability: {round(probability,4)}")

        for threshold in THRESHOLDS:
            prediction= int(probability>=threshold)
            print(
                threshold,
                "CRITICAL" if prediction==1 else "NORMAL")

# TODO 8: After threshold selection, evaluate the chosen threshold on the test
# set once. Report precision, recall, accuracy, F1, confusion matrix, and cost.

    test_probabilities= classification_pipeline.predict_proba(X_test)[:,1]
    test_result=calculate_metrics(y_test, test_probabilities, best_threshold)
    print("Final result")
    print(test_result)


if __name__ == "__main__":
    # TODO: Implement the exercise above and call your main function here.
    main()


    # 8. Compare L1 and L2 regularization
    # Decision trees do not use L1/L2 penalties, so use LogisticRegression
    # for this section. Build a Pipeline with StandardScaler followed by
    # LogisticRegression. Compare l1_ratio=1 (L1) and l1_ratio=0 (L2), trying a
    # few C values (C is inverse regularization strength: smaller C means
    # stronger regularization). Use solver="saga" to support both settings.
    # Use cross-validation on training data for comparisons. Any scaling must
    # happen inside the Pipeline so each fold learns its scaler from that
    # fold's training portion and avoids data leakage.
    # After selecting settings without looking at test results, refit on the
    # combined training and validation data and evaluate once on the test set.
    # Compare L1 and L2 scores and briefly describe how stronger regularization
    # affected performance and model complexity.
    #
    # TODO: import the needed sklearn components, run the comparison, and
    #       record your observations.
    
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from day06.classification_exercise import RANDOM_STATE

def compare_regularization(X_train, y_train):

    # Define the range of C values to test
    C_values = [0.01, 0.1, 1, 10, 100]

    # Set up StratifiedKFold for cross-validation
    sff = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    for regularization, l1_ratio in [('L1', 1), ('L2', 0)]:
        print(f"\nEvaluating {regularization} regularization")

        for C in C_values:
            pipeline = Pipeline([
                ('scaler', StandardScaler()),
                ('logreg', LogisticRegression(
                    l1_ratio=l1_ratio,
                    C=C,
                    solver='saga',
                    random_state=RANDOM_STATE,
                    max_iter=20000,
                ))
            ])

            scores = cross_val_score(
                pipeline, X_train, y_train, cv=sff, scoring='accuracy'
            )
            print(f"C: {C}, CV Mean Accuracy: {scores.mean():.4f}, Std Dev: {scores.std():.4f}")







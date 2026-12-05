import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

def run_baseline(X: np.ndarray, y: np.ndarray) -> None:
    """
    Evaluates baseline models (KNN, SVM, RF) using all 7129 features.
    Applies VarianceThreshold and StandardScaler inside the CV pipeline
    to ensure a fair, leakage-free comparison with the optimized models.
    """
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=63)

    # Models wrapped in leakage-free pipelines
    models = {
        'KNN': make_pipeline(
            VarianceThreshold(threshold=0.0), 
            StandardScaler(), 
            KNeighborsClassifier(n_neighbors=3)
        ),
        'SVM (Linear)': make_pipeline(
            VarianceThreshold(threshold=0.0), 
            StandardScaler(), 
            SVC(kernel='linear', random_state=63)
        ),
        'Random Forest': make_pipeline(
            VarianceThreshold(threshold=0.0), 
            StandardScaler(), 
            RandomForestClassifier(n_estimators=100, random_state=63)
        )
    }

    scoring = ['accuracy', 'precision', 'recall', 'f1']

    print("\n" + "="*50)
    print(" BASELINE PERFORMANCE (10-Fold CV, All Features) ".center(50, "="))
    print("="*50)

    for name, pipeline in models.items():
        # n_jobs=-1 runs the 10 folds in parallel for speed
        results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        acc = np.mean(results['test_accuracy'])
        prec = np.mean(results['test_precision'])
        rec = np.mean(results['test_recall'])
        f1 = np.mean(results['test_f1'])
        
        print(f"\n[{name.upper()}]")
        print(f"  Accuracy  : {acc:.4f}")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1-Score  : {f1:.4f}")

    print("\n" + "="*50 + "\n")
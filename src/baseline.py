import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import make_scorer, matthews_corrcoef

def run_baseline(X: np.ndarray, y: np.ndarray) -> dict:
    """
    Evaluates baseline models and returns advanced medical metrics (F1, MCC, Accuracy)
    for the KNN model to be compared with optimized results.
    """
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=63)
    mcc_scorer = make_scorer(matthews_corrcoef)
    
    scoring = {
        'accuracy': 'accuracy',
        'f1': 'f1',
        'mcc': mcc_scorer
    }

    models = {
        'KNN': make_pipeline(VarianceThreshold(threshold=0.0), StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
        'SVM (Linear)': make_pipeline(VarianceThreshold(threshold=0.0), StandardScaler(), SVC(kernel='linear', random_state=63)),
        'Random Forest': make_pipeline(VarianceThreshold(threshold=0.0), StandardScaler(), RandomForestClassifier(n_estimators=100, random_state=63))
    }

    print("\n" + "="*60)
    print(" BASELINE PERFORMANCE (10-Fold CV, All Features) ".center(60, "="))
    print("="*60)

    # Defensive programming: Default values in case KNN is removed
    knn_final_metrics = {'accuracy': 0.0, 'f1': 0.0, 'mcc': 0.0}

    for name, pipeline in models.items():
        results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
        acc = np.mean(results['test_accuracy'])
        f1 = np.mean(results['test_f1'])
        mcc = np.mean(results['test_mcc'])
        
        print(f"\n[{name.upper()}]")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1-Score : {f1:.4f}")
        print(f"  MCC      : {mcc:.4f}")
        
        if name == 'KNN':
            knn_final_metrics = {'accuracy': acc, 'f1': f1, 'mcc': mcc}

    print("\n" + "="*60 + "\n")
    return knn_final_metrics
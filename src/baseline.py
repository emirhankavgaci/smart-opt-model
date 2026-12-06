import time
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
    Evaluates baseline models and returns advanced medical metrics (F1, MCC, Accuracy, Time)
    for KNN, Linear SVM, and Random Forest.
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

    all_metrics = {}
    knn_final_metrics = {'accuracy': 0.0, 'f1': 0.0, 'mcc': 0.0, 'time': 0.0}

    for name, pipeline in models.items():
        t0 = time.time()
        results = cross_validate(pipeline, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        elapsed = time.time() - t0
        
        acc = float(np.mean(results['test_accuracy']))
        f1 = float(np.mean(results['test_f1']))
        mcc = float(np.mean(results['test_mcc']))
        
        print(f"\n[{name.upper()}]")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  F1-Score : {f1:.4f}")
        print(f"  MCC      : {mcc:.4f}")
        print(f"  Time (s) : {elapsed:.2f}s")
        
        model_info = {'accuracy': acc, 'f1': f1, 'mcc': mcc, 'time': elapsed}
        all_metrics[name] = model_info
        
        if name == 'KNN':
            knn_final_metrics = model_info.copy()

    # Keep top-level keys for backward compatibility while also storing 'all_models'
    knn_final_metrics['all_models'] = all_metrics
    print("\n" + "="*60 + "\n")
    return knn_final_metrics
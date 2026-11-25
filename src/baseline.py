import numpy as np
import os
from sklearn.model_selection import cross_validate, StratifiedKFold
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from preprocessing import load_and_preprocess_data

def run_baseline(X: np.ndarray, y: np.ndarray) -> None:
    """Evaluates baseline classification models using 10-Fold CV."""
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=63)

    models = {
        'SVM (Linear)': SVC(kernel='linear', random_state=63),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=63),
        'KNN': KNeighborsClassifier(n_neighbors=3)
    }

    scoring = ['accuracy', 'precision', 'recall', 'f1']

    print("\n" + "="*50)
    print(" BASELINE PERFORMANCE (10-Fold CV, All Features) ".center(50, "="))
    print("="*50)

    for name, model in models.items():
        results = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        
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

if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    filepath = os.path.join(BASE_DIR, 'data', 'raw', 'leukemia.arff')
    
    X, y, _ = load_and_preprocess_data(filepath)
    run_baseline(X, y)
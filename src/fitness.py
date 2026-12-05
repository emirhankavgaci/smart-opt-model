import numpy as np
from typing import Tuple
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier

class FeatureSelectionFitness:
    """
    Evaluates the quality of a selected feature subset (genes) using cross-validation.
    Returns a multi-objective fitness score balancing error rate and feature reduction.
    """
    def __init__(self, X: np.ndarray, y: np.ndarray, classifier: str = 'knn', alpha: float = 0.99, random_state: int = 63):
        self.X = X
        self.y = y
        self.total_features = X.shape[1]
        
        # Trade-off parameter: 99% importance to Error Rate, 1% to Feature Size
        self.alpha = alpha 
        
        # 10-Fold CV ensures robust evaluation across all data splits
        self.cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
        self.classifier_name = classifier.lower()
        self.random_state = random_state

    def _build_model_pipeline(self):
        """Builds a leakage-free pipeline with variance filter, scaler, and classifier."""
        # Select base classifier
        if self.classifier_name == 'knn':
            clf = KNeighborsClassifier(n_neighbors=3)
        elif self.classifier_name == 'svm':
            clf = SVC(kernel='linear', random_state=self.random_state)
        elif self.classifier_name == 'rf':
            clf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        else:
            raise ValueError("Unsupported classifier! Use 'knn', 'svm', or 'rf'.")
        
        # Pipeline: Filter 0-variance -> Scale Data -> Classify
        return make_pipeline(
            VarianceThreshold(threshold=0.0), 
            StandardScaler(), 
            clf
        )

    def evaluate(self, binary_mask: np.ndarray) -> Tuple[float, float, int]:
        """
        Takes a binary array (e.g., [1, 0, 1...]) representing selected genes.
        Returns: (fitness_score, f1_score, selected_gene_count)
        """
        # Find the index of genes where the mask is 1
        selected_indices = np.where(binary_mask == 1)[0]
        selected_count = len(selected_indices)

        # Extreme case penalty: If the optimizer selects 0 genes, fitness is terrible (1.0)
        if selected_count == 0:
            return 1.0, 0.0, 0

        # Slice the dataset to keep only the selected genes
        X_subset = self.X[:, selected_indices]
        pipeline = self._build_model_pipeline()

        # Run 10-Fold CV and get the average F1-Score
        f1_scores = cross_val_score(pipeline, X_subset, self.y, cv=self.cv, scoring='f1', n_jobs=-1)
        mean_f1 = np.mean(f1_scores)

        # Multi-objective calculation
        error_rate = 1.0 - mean_f1
        feature_ratio = selected_count / self.total_features
        
        # Lower fitness is better (Minimization problem)
        fitness = (self.alpha * error_rate) + ((1.0 - self.alpha) * feature_ratio)

        return fitness, mean_f1, selected_count
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


class FeatureSelectionFitness:
    def __init__(self, X, y, classifier_name='knn', alpha=0.95, random_state=63):
        """
        X: Ham (ölçeklenmemiş) özellik matrisi (72, 7129)
        y: Etiket vektörü (72,)
        classifier_name: 'knn', 'svm' veya 'rf'
        alpha: Sınıflandırma başarısı ağırlığı (1 - alpha ise özellik azaltma ağırlığıdır)
        """
        self.X = X
        self.y = y
        self.total_features = X.shape[1]
        self.alpha = alpha
        self.random_state = random_state
        self.cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=random_state)
        self.classifier_name = classifier_name.lower()

    def _get_model(self):
        if self.classifier_name == 'knn':
            clf = KNeighborsClassifier(n_neighbors=3)
        elif self.classifier_name == 'svm':
            clf = SVC(kernel='linear', random_state=self.random_state)
        elif self.classifier_name == 'rf':
            clf = RandomForestClassifier(n_estimators=100, random_state=self.random_state)
        else:
            raise ValueError("Desteklenmeyen sınıflandırıcı! 'knn', 'svm' veya 'rf' seçin.")
        
        # Data leakage (veri sızıntısı) olmaması için StandardScaler CV içinde uygulanır
        return make_pipeline(StandardScaler(), clf)

    def evaluate(self, binary_mask):
        """
        binary_mask: 0 ve 1'lerden oluşan (7129,) boyutlu numpy dizisi
        Dönüş: fitness_value (minimize edilecek değer), f1_score, selected_count
        """
        selected_indices = np.where(binary_mask == 1)[0]
        selected_count = len(selected_indices)

        # Hiçbir özellik seçilmediyse en kötü ceza puanını döndür
        if selected_count == 0:
            return 1.0, 0.0, 0

        X_subset = self.X[:, selected_indices]
        model = self._get_model()

        # 10-Fold CV ile F1-Score hesapla
        f1_scores = cross_val_score(model, X_subset, self.y, cv=self.cv, scoring='f1', n_jobs=-1)
        mean_f1 = np.mean(f1_scores)

        # Çok amaçlı ağırlıklı fitness fonksiyonu (Minimize edilir)
        error_rate = 1.0 - mean_f1
        feature_ratio = selected_count / self.total_features
        fitness = self.alpha * error_rate + (1.0 - self.alpha) * feature_ratio

        return fitness, mean_f1, selected_count
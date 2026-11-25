import io
import re
import numpy as np
import pandas as pd
from typing import Tuple
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess_data(filepath: str) -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    """Loads ARFF dataset, cleans header formatting, and standardizes features."""
    print(f"[*] Loading dataset from: {filepath}")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()

    # Fix ARFF header spacing issues (e.g., '{ ALL , AML }' -> '{ALL,AML}')
    content = re.sub(
        r'(@ATTRIBUTE\s+\S+\s*\{)([^}]+)(\})',
        lambda m: m.group(1) + ','.join(val.strip() for val in m.group(2).split(',')) + m.group(3),
        content,
        flags=re.IGNORECASE
    )

    data, _ = arff.loadarff(io.StringIO(content))
    df = pd.DataFrame(data)

    X = df.drop('CLASS', axis=1)
    y = df['CLASS']

    # Decode byte strings and encode target labels
    y = y.apply(lambda x: x.decode('utf-8').strip() if isinstance(x, bytes) else str(x).strip())
    
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print(f"[+] Data processed successfully. Samples: {X_scaled.shape[0]}, Features: {X_scaled.shape[1]}")
    print(f"[-] Class mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    return X_scaled, y_encoded, X.columns
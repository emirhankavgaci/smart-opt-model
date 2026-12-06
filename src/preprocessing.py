import io
import re
import numpy as np
import pandas as pd
from typing import Tuple
from scipy.io import arff
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(filepath: str) -> Tuple[np.ndarray, np.ndarray, pd.Index]:
    """
    Reads the ARFF file, fixes header spacing issues, and encodes labels.
    Variance thresholding and scaling are left to the CV pipeline to avoid data leakage.
    """
    print(f"Loading data from: {filepath} ...")

    # 1. Read the raw text file 
    with open(filepath, 'r', encoding='utf-8') as f:
        raw_content = f.read()

    # 2. Fix spacing issues in nominal attributes (e.g., '{ ALL , AML }' -> '{ALL,AML}')
    cleaned_content = re.sub(
        r'(@ATTRIBUTE\s+\S+\s*\{)([^}]+)(\})',
        lambda m: m.group(1) + ','.join(val.strip() for val in m.group(2).split(',')) + m.group(3),
        raw_content,
        flags=re.IGNORECASE
    )

    # 3. Load data into a Pandas DataFrame
    data, _ = arff.loadarff(io.StringIO(cleaned_content))
    df = pd.DataFrame(data)

    # 4. Separate features and target
    X = df.drop('CLASS', axis=1)
    y = df['CLASS']

    # 5. Convert byte strings to normal strings if necessary and encode labels (0, 1)
    y = y.apply(lambda val: val.decode('utf-8').strip() if isinstance(val, bytes) else str(val).strip())
   
    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    print(f"Data loaded. Samples: {X.shape[0]}, Features: {X.shape[1]}")
    print(f"Classes: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")

    # Return features as a NumPy array, encoded targets, and feature names
    return X.values, y_encoded, X.columns
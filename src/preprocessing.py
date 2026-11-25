import io
import re
from scipy.io import arff
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_preprocess_data(filepath):


    with open(filepath, 'r', encoding='utf-8') as f: #{ ALL, AML } sorunu
        content = f.read()

    content = re.sub(
        r'(@ATTRIBUTE\s+\S+\s*\{)([^}]+)(\})',
        lambda m: m.group(1) + ','.join(val.strip() for val in m.group(2).split(',')) + m.group(3),
        content,
        flags=re.IGNORECASE
    )
    
    data, meta = arff.loadarff(io.StringIO(content)) # data yükleme
    df = pd.DataFrame(data)

    X = df.drop('CLASS', axis=1) # hedef değişkeni ayırma
    y = df['CLASS']

    
    y = y.apply(lambda x: x.decode('utf-8').strip() if isinstance(x, bytes) else x) # hedefi sayısala çevirme
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    
    scaler = StandardScaler() # standardizasyon
    X_scaled = scaler.fit_transform(X) 
    
    print(f"Veri başarıyla işlendi! {X_scaled.shape[0]} örnek, {X_scaled.shape[1]} özellik bulundu.")
    return X_scaled, y_encoded, X.columns
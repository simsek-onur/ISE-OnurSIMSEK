import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import warnings
warnings.filterwarnings('ignore')

def load_dataset(dataset_name, sensitive_index):
    data = pd.read_csv(f'dataset/processed_{dataset_name}.csv')
    model = load_model(f'DNN/model_processed_{dataset_name}.h5')

    feature_names = list(data.columns[:-1])
    X = data[feature_names].values

    config = {
        'model': model,
        'feature_names': feature_names,
        'sensitive_index': sensitive_index,
        'sensitive_values': np.unique(X[:, sensitive_index]),
        'feature_mins': X.min(axis=0).astype(int),
        'feature_maxs': X.max(axis=0).astype(int),
        'num_features': len(feature_names)
    }

    return config
import numpy as np

def evaluate_pair(sample, config):
    sample_a = sample.copy()
    sample_b = sample.copy()
    sample_a[config['sensitive_index']] = config['sensitive_values'][0]
    sample_b[config['sensitive_index']] = config['sensitive_values'][1]

    pred_a = config['model'].predict(sample_a.reshape(1, -1), verbose=0)[0][0]
    pred_b = config['model'].predict(sample_b.reshape(1, -1), verbose=0)[0][0]

    label_a = int(pred_a > 0.5)
    label_b = int(pred_b > 0.5)
    is_discriminatory = (label_a != label_b)
    fitness = abs(pred_a - pred_b)

    return is_discriminatory, fitness
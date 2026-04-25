import numpy as np
from evaluate import evaluate_pair

def random_search(budget, config):
    disc_count = 0
    for i in range(budget):
        sample = np.array([
            np.random.randint(config['feature_mins'][j], config['feature_maxs'][j] + 1)
            for j in range(config['num_features'])
        ])
        is_disc, _ = evaluate_pair(sample, config)
        if is_disc:
            disc_count += 1
    return disc_count / budget
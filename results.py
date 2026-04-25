from scipy.stats import wilcoxon
from datetime import datetime
import numpy as np
import pandas as pd
import os

def save_results(rs_results, pso_results, label, dataset_name, budget, num_runs):
    print(f"\n=== Results for {label} ===")
    print(f"Random Search avg: {np.mean(rs_results):.4f}")
    print(f"PSO avg: {np.mean(pso_results):.4f}")
    print(f"Improvement: {np.mean(pso_results) / np.mean(rs_results):.1f}x")

    stat, p_value = wilcoxon(pso_results, rs_results)
    print(f"Wilcoxon p-value: {p_value:.6e}")
    if p_value < 0.05:
        print("Result is statistically significant!")
    else:
        print("Result is NOT statistically significant.")

    os.makedirs('results', exist_ok=True)
    df = pd.DataFrame({
        'Run': list(range(1, num_runs + 1)),
        'RS': rs_results,
        'PSO': pso_results
    })
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_name = f'results/{dataset_name}_results_{timestamp}.csv'
    df.to_csv(csv_name, index=False)
    print(f"Results saved as {csv_name}")
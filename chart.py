from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np

def save_chart(rs_results, pso_results, label, dataset_name):
    plt.figure(figsize=(8, 5))
    x = np.arange(2)
    width = 0.3
    plt.bar(x[0], np.mean(rs_results), width, label='Random Search (RS)', color='#378ADD')
    plt.bar(x[1], np.mean(pso_results), width, label='PSO', color='#D85A30')
    plt.ylabel('Average IDI Ratio')
    plt.title(f'Average IDI Ratio: PSO vs Random Search ({label})')
    plt.xticks(x, ['Random Search', 'PSO'])
    plt.legend()
    plt.tight_layout()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    chart_name = f'results/results_{dataset_name}_{timestamp}.png'
    plt.savefig(chart_name, dpi=300)
    print(f"\nChart saved as {chart_name}")
from config import load_dataset
from random_search import random_search
from pso import particle_swarm_optimization
from chart import save_chart
from results import save_results
import numpy as np

datasets = {
    "1": ("adult", 1, "ADULT - Gender"),
    "2": ("compas", 0, "COMPAS - Sex"),
    "3": ("dutch", 0, "DUTCH - Sex"),
    "4": ("credit_with_numerical", 1, "CREDIT - Sex")
}

print("=== AI Model Fairness Testing Tool ===\n")
print("Available datasets:")
for key, (_, _, label) in datasets.items():
    print(f"  {key}. {label}")

choice = input("\nSelect a dataset (1-4): ")
dataset_name, sensitive_index, label = datasets[choice]

budget = int(input("Enter budget (default 1000): ") or "1000")
num_runs = int(input("Enter number of runs (default 30): ") or "30")

config = load_dataset(dataset_name, sensitive_index)

print(f"\nDataset: {label}")
print(f"Budget: {budget} | Runs: {num_runs}\n")

rs_results = []
pso_results = []

for i in range(num_runs):
    print(f"Run {i+1}/{num_runs}")
    rs = random_search(budget, config)
    pso = particle_swarm_optimization(budget, config)
    rs_results.append(rs)
    pso_results.append(pso)
    print(f"  RS: {rs:.4f} | PSO: {pso:.4f}")

save_results(rs_results, pso_results, label, dataset_name, budget, num_runs)
save_chart(rs_results, pso_results, label, dataset_name)
import numpy as np
import math
import pandas as pd
from scipy.stats import norm

U = np.random.normal(0.0, 1.0, 5000)
Z = np.random.normal(0.0, 1.0, 5000)
Y_t = 5_000_000
beta = 0.63

probs = np.array([0.006, 0.011, 0.018, 0.033, 0.098, 0.735, 0.073, 0.026])


def compute_delta_ys(U, Z, beta):
    return (beta * Z + math.sqrt(1 - beta**2) * U)

def calculate_rating_migration_thresholds(probs):
    cum_probs = probs.cumsum()[:-1]
    thresholds_z = norm.ppf(cum_probs)
    return thresholds_z

def assign_ratings(delta_Ys, thresholds_in_value):
    labels = ['D','CCC','B','BB','BBB','A','AA','AAA']
    bins = np.concatenate(([-np.inf], thresholds_in_value, [np.inf]))
    ratings = pd.cut(delta_Ys, bins=bins, labels=labels, right=True, include_lowest=True)
    return np.array(ratings.astype(str))

def calculate_losses_for_scenarios(ratings):
    losses = []
    for rating in ratings:
        if rating == 'AAA':
            losses.append(+0.05 * Y_t)
        if rating == 'AA':
            losses.append(+0.02 * Y_t)
        if rating == 'A':
            losses.append(0)
        if rating == 'BBB':
            losses.append(0.01 * Y_t)
        if rating == 'BB':
            losses.append(-0.03 * Y_t)
        if rating == 'B':
            losses.append(-0.08 * Y_t)
        if rating == 'CCC':
            losses.append(-0.16 * Y_t)
        if rating == 'D':
            losses.append(-0.55 * Y_t)
    return losses

def calculate_var(q, losses):
    var_threshold = np.percentile(losses, 100-q)
    return var_threshold

def main():
    delta_Ys = compute_delta_ys(U, Z, beta)
    print("Computed delta_Ys:", delta_Ys)
    thresholds_in_value = calculate_rating_migration_thresholds(probs)
    print("Rating migration thresholds in value:", thresholds_in_value)
    ratings = assign_ratings(delta_Ys, thresholds_in_value)
    print("Assigned ratings:", ratings)
    relative_value_counts = pd.Series(ratings).value_counts()/5000*100
    print(relative_value_counts)
    losses = calculate_losses_for_scenarios(ratings)
    expected_loss = pd.Series(losses).mean()
    print("Expected loss: ", expected_loss * -1)
    print("99th percentile VaR: ", calculate_var(99, losses) * - 1)


if __name__ == "__main__":
    main()
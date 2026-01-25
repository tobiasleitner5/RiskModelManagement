import numpy as np
import pandas as pd
from scipy.stats import norm

# --- 1. CONFIGURATION ---
investment_value = 5_000_000
beta = 0.63
n_simulations = 5000

# Migration Table (Probabilities and P/L)
# Ordered from WORST (D) to BEST (AAA) for threshold calculation logic
data = [
    {'Rating': 'D',   'Prob': 0.006, 'PL_Pct': -0.55},
    {'Rating': 'CCC', 'Prob': 0.011, 'PL_Pct': -0.16},
    {'Rating': 'B',   'Prob': 0.018, 'PL_Pct': -0.08},
    {'Rating': 'BB',  'Prob': 0.033, 'PL_Pct': -0.03},
    {'Rating': 'BBB', 'Prob': 0.098, 'PL_Pct': -0.01},
    {'Rating': 'A',   'Prob': 0.735, 'PL_Pct':  0.00},
    {'Rating': 'AA',  'Prob': 0.073, 'PL_Pct':  0.02},
    {'Rating': 'AAA', 'Prob': 0.026, 'PL_Pct':  0.05}
]
df_ratings = pd.DataFrame(data)

# --- 2. THRESHOLD CALIBRATION ---
# Cumulative probability
df_ratings['Cum_Prob'] = df_ratings['Prob'].cumsum()
# Inverse standard normal distribution (to find Z-score cutoffs)
df_ratings['Threshold'] = norm.ppf(df_ratings['Cum_Prob'])
# Bin thresholds (excluding the last one which is infinity)
thresholds = df_ratings['Threshold'].values[:-1]

# --- 3. SIMULATION (One-Factor Model) ---
np.random.seed(42)
Z = np.random.normal(0, 1, n_simulations)
U = np.random.normal(0, 1, n_simulations)
dY = beta * Z + np.sqrt(1 - beta**2) * U

# --- 4. MAPPING TO NEW RATINGS ---
# Define bin edges: (-inf, Thresh_D, ..., Thresh_AA, +inf)
bins = np.concatenate(([-np.inf], thresholds, [np.inf]))
labels = df_ratings['Rating'].tolist()

# Assign ratings based on Asset Value Change (dY)
simulated_ratings = pd.cut(dY, bins=bins, labels=labels)

# Create Simulation DataFrame
sim_df = pd.DataFrame({
    'Simulation_ID': np.arange(1, n_simulations + 1),
    'Asset_Value_Change': dY,
    'New_Rating': simulated_ratings
})

# --- 5. CALCULATE LOSSES IN EUR ---
# Map P/L percentages to the new ratings
pl_map = df_ratings.set_index('Rating')['PL_Pct'].to_dict()
sim_df['PL_Pct'] = sim_df['New_Rating'].map(pl_map).astype(float)
sim_df['Profit_Loss_EUR'] = sim_df['PL_Pct'] * investment_value

# --- 6. VAR CALCULATION (99%) ---
# VaR is the loss at the 1st percentile (the left tail of the profit distribution)
var_threshold = np.percentile(sim_df['Profit_Loss_EUR'], 1)
credit_var_99 = -var_threshold

# Add the Credit-VaR value to the DataFrame (for the CSV)
sim_df['Credit_VaR_99'] = credit_var_99

# --- 7. VERIFICATION (NEW STEP) ---
# Calculate the simulated frequencies
sim_counts = sim_df['New_Rating'].value_counts(normalize=True).reset_index()
sim_counts.columns = ['Rating', 'Simulated_Freq']

# Merge with the original theoretical probabilities
verification_df = pd.merge(df_ratings[['Rating', 'Prob']], sim_counts, on='Rating', how='left')

# Fill NaN with 0 (in case a rating never happens)
verification_df['Simulated_Freq'] = verification_df['Simulated_Freq'].fillna(0)

# Calculate the difference
verification_df['Difference'] = verification_df['Simulated_Freq'] - verification_df['Prob']

print("\n--- Model Verification (Step 5 of Assignment) ---")
print(verification_df[['Rating', 'Prob', 'Simulated_Freq', 'Difference']].to_string(index=False))
print("\n-----------------------------------------------")
print(f"Credit-VaR (99%): EUR {credit_var_99:,.2f}")

# --- 8. EXPORT TO CSV ---
sim_df.to_csv('credit_risk_simulation_output.csv', index=False, sep=';', decimal=',')
print("File 'credit_risk_simulation_output.csv' generated successfully.")
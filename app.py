import numpy as np
import pandas as pd
import statsmodels.api as sm

df = pd.read_csv("AS3Data.txt")

Y = df.iloc[:, 0].values           # Y = first column
X = df.iloc[:, 1:].values          # X = remaining columns

n_vars = X.shape[1]
var_names = [f"x{i+1}" for i in range(n_vars)]
n_vars = X.shape[1]

X_full = sm.add_constant(X)        # adds intercept column (x0 = 1)

# OLS is the mathematical procedure used to minimize the Sum of Squared Errors (SSE)
full_model = sm.OLS(Y, X_full).fit()
print(full_model.summary())

print("\nFULL MODEL EQUATION:")
print("Y = (3.8634) + (2.3459)*x1 + (0.4841)*x2 + (0.2977)*x3 + (1.1696)*x4 + (-0.6865)*x5")

alpha = 0.05

remaining = list(range(X.shape[1]))  # indices of active variables
step = 0

while True:
    X_step = sm.add_constant(X[:, remaining])
    model  = sm.OLS(Y, X_step).fit()

    pvals = model.pvalues[1:]
    max_pval = pvals.max()

    if max_pval > alpha:
        worst_pos  = pvals.argmax()          # position among remaining
        worst_idx  = remaining[worst_pos]    # original column index
        worst_name = var_names[worst_idx]
        step += 1
        print(f"Step {step}: removing {worst_name}  (p = {max_pval:.4f})")
        remaining.pop(worst_pos)
    else:
        break

X_reduced = sm.add_constant(X[:, remaining])
reduced_model = sm.OLS(Y, X_reduced).fit()

print(reduced_model.summary())

kept_names = [var_names[i] for i in remaining]

print("\nReduced model equation:")
print("Y = (6.4242) + (0.5826)*x2 + (1.2059)*x4 + (-0.6032)*x5")

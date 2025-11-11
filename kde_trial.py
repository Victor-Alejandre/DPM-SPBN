import numpy as np
import pandas as pd
import pybnesian as pb
from scipy.stats import norm
# Load data

df = pd.read_csv("xy_data.csv")
predicted = pd.read_csv("predicted_conditional_densities.csv")
print(df.columns)

# Create a grid for x1, x2, x3
x_vals = np.linspace(0, 1, 51)  # 51 values from 0 to 1
x1_grid, x2_grid, x3_grid = np.meshgrid(x_vals, [0.5], [0.5])  # Fix x2 and x3 for simplicity

# Flatten the grid and stack as (n_points, 3)
xpred = np.column_stack((x1_grid.ravel(), x2_grid.ravel(), x3_grid.ravel()))  # shape (51, 3)

# Now xpred is 2D and can be repeated row-wise
n_repeats = 100  # or 500 as before
x_repeated = np.repeat(xpred, repeats=n_repeats, axis=0)  # shape (5100, 3)
'''
# Repeat each x value 500 times to match length of y
x_repeated = np.repeat(xpred, repeats=n_repeats)
print(x_repeated.shape)
# Combine with y into a single DataFrame
result_df = pd.DataFrame({
    "x": x_repeated,
    "y": predicted["y"].values
})

print(result_df.head())


# Kernel Density Estimation
ckde = pb.CKDE(variable = 'y', evidence = ['x'], bandwidth_selector = pb.UCV())
ckde.fit(df)
# Predict the density at xpred
density = np.exp(ckde.logl(result_df))

# x and y from your result_df
x = result_df["x"].values
y = result_df["y"].values

# Compute the components
p = np.exp(-2 * x)
dens1 = norm.pdf(y, loc=x, scale=np.sqrt(0.01))   # N(y | x, 0.01)
dens2 = norm.pdf(y, loc=x**4, scale=np.sqrt(0.04))  # N(y | x^4, 0.04)

# Total density
true_density = p * dens1 + (1 - p) * dens2
'''

x_repeated = np.repeat(xpred, repeats=n_repeats, axis=0)  # shape (n_points * n_repeats, 3)
print(x_repeated.shape)

# Combine with predicted y values (must match in length)
result_df = pd.DataFrame({
    "x1": x_repeated[:, 0],
    "x2": x_repeated[:, 1],
    "x3": x_repeated[:, 2],
    "y": predicted["y"].values
})
print(result_df.head())

# Fit CKDE on the training data
ckde = pb.CKDE(variable='y', evidence=['x1', 'x2', 'x3'], bandwidth_selector=pb.UCV())
ckde.fit(df)  # df contains training data with x1, x2, x3, y

# Predict the estimated density at result_df points
density = np.exp(ckde.logl(result_df))

# Extract individual variables
x1 = result_df["x1"].values
x2 = result_df["x2"].values
x3 = result_df["x3"].values
y = result_df["y"].values

# Compute the mixture weight
p = np.exp(-2 * (x1 + x2 + x3) / 3)

# True model: mean functions
mean1 = x1 * x2 + 0.5 * x2**3 - 0.3 * x3**4
mean2 = x1**3 + x2 + x3**2

# Densities for the two components
dens1 = norm.pdf(y, loc=mean1, scale=np.sqrt(0.01))
dens2 = norm.pdf(y, loc=mean2, scale=np.sqrt(0.04))

# Mixture true density
true_density = p * dens1 + (1 - p) * dens2

f_hat_vals = predicted["f_hat"].values

# Compute MAE for f_hat
mae_f_hat = np.mean(np.abs(f_hat_vals - true_density))

# Compute MAE for density (numpy array)
mae_density = np.mean(np.abs(density - true_density))

# Print results
print(f"MAE (DPP): {mae_f_hat:.6f}")
print(f"MAE (KDE): {mae_density:.6f}")
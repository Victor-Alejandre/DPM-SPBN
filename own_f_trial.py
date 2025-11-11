import pandas as pd
import numpy as np
from scipy import stats
import pybnesian as pb

results = []

for i in range(1, 21):
    try:
        # Load files
        df = pd.read_csv(f"xy_data_lddp_complex_{i}_150.csv")
        predicted_conditional = pd.read_csv(f"predicted_conditional_densities_complex_{i}_150.csv")
        predicted_lddp = pd.read_csv(f"predicted_conditional_lddp_densities_complex_{i}_150.csv")

        # Extract inputs
        result_df = predicted_conditional[["x1", "x2", "x3", "y"]].copy()

        # === CKDE ===
        ckde = pb.CKDE(variable='y', evidence=['x1', 'x2', 'x3'], bandwidth_selector=pb.UCV())
        ckde.fit(df)
        density_kde = np.exp(ckde.logl(result_df))

        # === DPP ===
        f_hat_dpp = predicted_conditional["f_hat"].values

        # === LDDP ===
        f_hat_lddp = predicted_lddp["f_hat"].values

        # === True density ===
        def compute_true_density_complex(row):
            x1, x2, x3, y = row
            px1 = stats.norm(0, 2).pdf(x1)
            px2_given_x1 = (
                1/3 * stats.norm(x1**2, 0.5).pdf(x2) +
                1/3 * stats.norm(x1, 0.5).pdf(x2) +
                1/3 * stats.norm(-x1**2, 0.5).pdf(x2)
            )
            mu_x3 = 1 + 0.05 * x1**2 + 0.1 * x2
            px3_given_x12 = stats.norm(mu_x3, 1).pdf(x3)

            eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1 - 0.1 * x3)))
            w1 = eta / 3
            w2 = 2 * eta / 3
            w3 = eta
            w4 = 1 - eta

            py1 = stats.norm(x2 + 0.1 * x1, 0.5).pdf(y)
            py2 = stats.norm(-x2 + 0.1 * x3, 0.5).pdf(y)
            py3 = stats.norm((x2**2 + 0.5 * x1 * x3) / 100, 0.5).pdf(y)
            py4 = stats.norm(-(x2**2 + 0.5 * x1 * x3) / 100, 0.5).pdf(y)

            py_given_x = w1 * py1 + (w2 - w1) * py2 + (w3 - w2) * py3 + w4 * py4
            return px1 * px2_given_x1 * px3_given_x12 * py_given_x

        true_densities = result_df.apply(compute_true_density_complex, axis=1).values

        # === MAE ===
        mae_dpp = np.mean(np.abs(f_hat_dpp - true_densities))
        mae_kde = np.mean(np.abs(density_kde - true_densities))
        mae_lddp = np.mean(np.abs(f_hat_lddp - true_densities))

        print(f"i={i} | MAE (DPP): {mae_dpp:.6f} | MAE (KDE): {mae_kde:.6f} | MAE (LDDP): {mae_lddp:.6f}")

        # Save result
        results.append({
            "i": i,
            "MAE_DPP": mae_dpp,
            "MAE_KDE": mae_kde,
            "MAE_LDDP": mae_lddp
        })

    except Exception as e:
        print(f"Skipping i={i} due to error: {e}")

# Save all MAEs
mae_df = pd.DataFrame(results)
mae_df.to_csv("mae_summary_150_10000.csv", index=False)
print(mae_df)




def compute_true_density_complex(row):
            x1, x2, x3, y = row

            # x1: standard normal with higher variance
            px1 = stats.norm(0, 2).pdf(x1)

            # x2 | x1: 3-component mixture
            px2_given_x1 = (
                1/3 * stats.norm(x1**2, 0.5).pdf(x2) +
                1/3 * stats.norm(x1, 0.5).pdf(x2) +
                1/3 * stats.norm(-x1**2, 0.5).pdf(x2)
            )

            # x3 | x1, x2: nonlinear combination
            mu_x3 = 1 + 0.05 * x1**2 + 0.1 * x2
            px3_given_x12 = stats.norm(mu_x3, 1).pdf(x3)

            # y | x1, x2, x3: mixture with 4 components
            eta = 1 / (1 + np.exp(-(0.2 * x2 + 0.1 * x1 - 0.1 * x3)))
            w1 = eta / 3
            w2 = 2 * eta / 3
            w3 = eta
            w4 = 1 - eta

            # Component-wise conditional densities for y
            py1 = stats.norm(x2 + 0.1 * x1, 0.5).pdf(y)
            py2 = stats.norm(-x2 + 0.1 * x3, 0.5).pdf(y)
            py3 = stats.norm((x2**2 + 0.5 * x1 * x3) / 100, 0.5).pdf(y)
            py4 = stats.norm(-(x2**2 + 0.5 * x1 * x3) / 100, 0.5).pdf(y)

            py_given_x = w1 * py1 + (w2 - w1) * py2 + (w3 - w2) * py3 + w4 * py4

            return px1 * px2_given_x1 * px3_given_x12 * py_given_x

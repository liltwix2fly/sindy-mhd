import numpy as np
from src.data_loader import file_reader, load_mhd_trajectory
from src.library import build_continuity_library
from src.sindy_core import stlsq, r2_score, format_pde
import matplotlib.pyplot as plt

if __name__ == "__main__":
    HDF5_PATH = "data/MHD_Ma_0.7_Ms_0.5.hdf5"

    print("Inspecting HDF5 File:")
    file_reader(HDF5_PATH)

    print("\nLoading Trajectory")
    data = load_mhd_trajectory(HDF5_PATH, "t0_fields/density", "t1_fields/velocity", traj_i=0)
    rho, vel = data["rho"], data["vel"]

    print("\nSplitting Data")
    split_index = int(0.7*rho.shape[0])
    rho_tr, vel_tr = rho[:split_index], vel[:split_index]
    rho_te, vel_te = rho[split_index:], vel[split_index:]

    print("\nBuilding Library Matrix")
    dx, dy, dz, dt = data["dx"], data["dy"], data["dz"], data["dt"]

    Theta_tr, y_tr, names = build_continuity_library(rho_tr, vel_tr, dx, dy, dz, dt, n_sample=100_000, seed=42)
    Theta_te, y_te, _ = build_continuity_library(rho_te, vel_te, dx, dy, dz, dt, n_sample=50_000, seed=99)

    print(f"Condition Number (Train): {np.linalg.cond(Theta_tr):.2f}\n")

    print("Running STLSQ:")
    thresholds = np.linspace(0.05, 1.5, 30)
    results = []

    for thresh in thresholds:
        xi = stlsq(Theta_tr, y_tr, threshold=thresh, normalize=True)
        y_pred = Theta_te @ xi

        r2 = r2_score(y_te, y_pred)
        l2_err = np.linalg.norm(y_te-y_pred) / (np.linalg.norm(y_te) + 1e-10)
        active_terms = np.sum(np.abs(xi) > 1e-10)

        results.append((float(thresh), active_terms, float(r2), float(l2_err)))

        print(f"Threshold: {thresh:<5.2f} | Active: {active_terms:>2}/16 | Test R^2: {r2:.4f} | Rel-L2: {l2_err:.4f}")
        print(" ", format_pde("rho_t", xi, names))
        print("-"*60)

    by_k = {}
    for thresh, k, r2, l2_err in results:
        if k not in by_k or l2_err < by_k[k][0] - 1e-6:
            by_k[k] = [l2_err, thresh, thresh]
        elif np.isclose(l2_err, by_k[k][0], atol=1e-6):
            by_k[k][2] = thresh

    ks = sorted(by_k.keys())
    errs = [by_k[k][0] for k in ks]

    plt.figure(figsize=(7, 5))
    plt.plot(ks, errs, "o-", linewidth=2, markersize=7)
    for k in ks:
        t_lo, t_hi = by_k[k][1], by_k[k][2]
        label = f"λ={t_lo:.2f}" if np.isclose(t_lo, t_hi) else f"λ={t_lo:.2f}–{t_hi:.2f}"
        plt.annotate(label, (k, by_k[k][0]), textcoords="offset points", xytext=(6, 6), fontsize=8)

    plt.xlabel("Number of Active Terms (||ξ||₀)")
    plt.ylabel("Test Relative L2 Error")
    plt.title("SINDy Pareto / L-Curve (MHD_64 Continuity)")
    plt.xticks(range(0, 17, 2))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("l_curve.png", dpi=200)
    plt.show()
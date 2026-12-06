import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

# ---------------- Parameters ----------------
R = 1.987  # R in cal/(mol K)
f = 0.5    # initiator efficiency

alpha_p, alpha_m, alpha_s = 0.00048, 0.001, 0.001  # free volume expansion (K^-1)
Tgp, Tgm, Tgs = 387.0, 167.0, 181.0                # glass transition temperatures (K)

# Molar volumes (m^3/mol)
MW_M, MW_S = 0.1001, 0.0881          # kg/mol (MMA and Ethyl Acetate)
rho_M, rho_P, rho_S = 940.0, 1190.0, 900.0  # kg/m^3
vM = MW_M / rho_M
vP = MW_M / rho_P
vS = MW_S / rho_S
eps = vM - vP  # contraction coefficient

dH = -5.77e4     # J/mol
cp = 1900.0      # J/(kg K)
rho_in = 921.0   # kg/m^3
U = 165.0        # W/(m^2 K)
A = 6.0          # m^2
Tc = 380.0       # K
T_in = 298.0     # K

# Feed
phiM_in = 0.8
M_in = phiM_in / vM
S_in = (1.0 - phiM_in) / vS
I_in = 32.0      # mol/m^3

tau = 5400.0     # s residence time
V0 = 1.0         # m^3
Q_in = V0 / tau  # m^3/s


# ---------------- Kinetics & Gel Effect ----------------
def gt(T, vf):
    if vf > 0.1856 - 2.965e-4 * (T - 273.2):
        return 0.10575 * np.exp(17.15 * vf - 0.01715 * (T - 273.2))
    return 2.3e-6 * np.exp(75.0 * vf)


def gp(T, vf):
    if vf > 0.05:
        return 1.0
    return 7.1e-5 * np.exp(171.53 * vf)


def rate_constants(T, vf):
    k0_p = 4.92e5 * np.exp(-4353.0 / (R * T)) * 1e-3  # m^3/(mol s)
    k0_t = 9.80e7 * np.exp(-701.0 / (R * T)) * 1e-3   # m^3/(mol s)
    kp = k0_p * gp(T, vf)
    kt = k0_t * gt(T, vf)
    kd = 1.69e14 * np.exp(-30000.0 / (R * T))         # s^-1
    return kd, kp, kt


def free_volume(M, S, T):
    phi_m = vM * M
    phi_s = vS * S
    phi_p = 1.0 - phi_m - phi_s
    Vfp = 0.025 + alpha_p * max(T - Tgp, 0.0)
    Vfm = 0.025 + alpha_m * max(T - Tgm, 0.0)
    Vfs = 0.025 + alpha_s * max(T - Tgs, 0.0)
    return Vfp * phi_p + Vfm * phi_m + Vfs * phi_s


# ---------------- ODE System ----------------
def system(t, w, T_v=Tc, U_v=U, tau_v=tau, phiM_v=phiM_in):
    T, p, M, I, S = w
    Q_in_v = V0 / tau_v
    M_in_v = phiM_v / vM
    S_in_v = (1.0 - phiM_v) / vS
    rho_in_v = rho_in + (phiM_v - phiM_in) * (rho_M - rho_S)

    VF = free_volume(M, S, T)
    kd, kp, kt = rate_constants(T, VF)

    RM = (kp * (f * kd * max(I, 0.0) / kt) ** 0.5) * max(M, 0.0)
    Qout = max(Q_in_v - RM * eps * V0, 0.0)

    dMdt = (Q_in_v * M_in_v - Qout * M) / V0 - RM
    dIdt = (Q_in_v * I_in - Qout * I) / V0 - kd * I
    dSdt = (Q_in_v * S_in_v - Qout * S) / V0
    dpdt = (rho_in_v * Q_in_v - p * Qout) / V0
    dTdt = (
        (rho_in_v * Q_in_v / (V0 * p)) * (T_in - T)
        + (-dH * RM) / (p * cp)
        + (U_v * A * (T_v - T)) / (V0 * p * cp)
    )
    return [dTdt, dpdt, dMdt, dIdt, dSdt]


# ---------------- Numerical Jacobian & Stability ----------------
def Jacobian(w, T_v=Tc, U_v=U, tau_v=tau, phiM_v=phiM_in):
    step = 1e-8
    w = np.asarray(w, dtype=float)
    J = np.zeros((len(w), len(w)))
    for k in range(len(w)):
        dw = np.zeros(len(w))
        h = step * max(abs(w[k]), 1.0)
        dw[k] = h
        f_forward = np.asarray(system(0.0, w + dw, T_v, U_v, tau_v, phiM_v), dtype=float)
        f_back = np.asarray(system(0.0, w - dw, T_v, U_v, tau_v, phiM_v), dtype=float)
        J[:, k] = (f_forward - f_back) / (2.0 * h)
    return J


def classify_fixed_point(w_ss, T_v, U_v, tau_v, phi_v):
    J = Jacobian(w_ss, T_v, U_v, tau_v, phi_v)
    eigvals = np.linalg.eigvals(J)
    max_real = np.max(np.real(eigvals))
    is_stable = max_real < 0.0
    # Check if dominant eigenvalue has nonzero imaginary part (spiral / Hopf candidate)
    dom_idx = np.argmax(np.real(eigvals))
    is_oscillatory = abs(np.imag(eigvals[dom_idx])) > 1e-7
    return is_stable, is_oscillatory, eigvals


# ---------------- Steady-State Solver (Completed) ----------------
def solve_steady_states(T_v, U_v, tau_v, phi_v, prev_solutions=None):
    M_in_v = phi_v / vM
    S_in_v = max((1.0 - phi_v) / vS, 1.0)
    rho_in_v = rho_in + (phi_v - phiM_in) * (rho_M - rho_S)
    w_scale = np.array([350.0, 1000.0, max(M_in_v, 100.0), I_in, S_in_v])

    guesses = [
        np.array([T_v, rho_in_v, 0.98 * M_in_v, 0.95 * I_in, S_in_v]),
        np.array([325.0, 960.0, 0.80 * M_in_v, 0.70 * I_in, S_in_v]),
        np.array([350.0, 1000.0, 0.55 * M_in_v, 0.40 * I_in, S_in_v]),
        np.array([375.0, 1040.0, 0.30 * M_in_v, 0.20 * I_in, S_in_v]),
        np.array([405.0, 1080.0, 0.10 * M_in_v, 0.05 * I_in, S_in_v]),
        np.array([435.0, 1120.0, 0.02 * M_in_v, 0.01 * I_in, S_in_v]),
        np.array([470.0, 1150.0, 0.005 * M_in_v, 0.001 * I_in, S_in_v]),
    ]
    if prev_solutions:
        guesses = list(prev_solutions) + guesses

    unique_ss = []
    for g in guesses:
        sol_scaled, _, ier, _ = fsolve(
            lambda z: system(0.0, z * w_scale, T_v, U_v, tau_v, phi_v),
            g / w_scale,
            xtol=1e-11,
            full_output=True,
        )
        w_ss = sol_scaled * w_scale

        # Physical validity check
        if ier != 1 or np.any(w_ss < 0.0):
            continue
        if w_ss[0] < 250.0 or w_ss[0] > 700.0:
            continue
        if np.linalg.norm(system(0.0, w_ss, T_v, U_v, tau_v, phi_v)) > 1e-6:
            continue

        # Deduplicate fixed points using scaled Euclidean distance
        if not any(np.linalg.norm((w_ss - u) / w_scale) < 1e-4 for u in unique_ss):
            unique_ss.append(w_ss)

    # Sort branches from low temperature (extinction) to high temperature (ignition)
    unique_ss.sort(key=lambda x: x[0])
    return unique_ss


# ---------------- 1D Bifurcation Sweep ----------------
def run_bifurcation_sweep(param_name, param_values, T_base=360.0, U_base=120.0, tau_base=3600.0, phi_base=0.7):
    stable_pts = []
    unstable_pts = []
    prev_ss = None

    for val in param_values:
        T_v = val if param_name == "Tc" else T_base
        U_v = val if param_name == "U" else U_base
        tau_v = val if param_name == "tau" else tau_base

        ss_list = solve_steady_states(T_v, U_v, tau_v, phi_base, prev_solutions=prev_ss)
        prev_ss = ss_list

        M_in_v = phi_base / vM
        for w_ss in ss_list:
            is_stable, is_osc, eigvals = classify_fixed_point(w_ss, T_v, U_v, tau_v, phi_base)
            # Fractional monomer conversion accounting for volumetric contraction:
            # X_m = 1 - (Q_out * M) / (Q_in * M_in)
            VF = free_volume(w_ss[2], w_ss[4], w_ss[0])
            kd, kp, kt = rate_constants(w_ss[0], VF)
            RM = (kp * (f * kd * w_ss[3] / kt) ** 0.5) * w_ss[2]
            Q_in_v = V0 / tau_v
            Qout = max(Q_in_v - RM * eps * V0, 0.0)
            Xm = 1.0 - (Qout * w_ss[2]) / (Q_in_v * M_in_v)

            record = (val, w_ss[0], np.clip(Xm, 0.0, 1.0), np.max(np.real(eigvals)))
            if is_stable:
                stable_pts.append(record)
            else:
                unstable_pts.append(record)

    return np.array(stable_pts), np.array(unstable_pts)


def plot_bifurcation_diagrams():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    sweeps = [
        ("Tc", np.linspace(310.0, 385.0, 180), r"Jacket Temperature $T_c$ (K)"),
        ("U", np.linspace(60.0, 220.0, 180), r"Heat Transfer Coefficient $U$ (W m$^{-2}$ K$^{-1}$)"),
        ("tau", np.linspace(1200.0, 7200.0, 180), r"Residence Time $\tau$ (s)"),
    ]

    for ax, (pname, pvals, xlabel) in zip(axes, sweeps):
        st, unst = run_bifurcation_sweep(pname, pvals, T_base=360.0, U_base=120.0, tau_base=3600.0, phi_base=0.7)
        if len(st) > 0:
            ax.scatter(st[:, 0], st[:, 1], s=10, color="#1f77b4", label="Stable Fixed Point")
        if len(unst) > 0:
            ax.scatter(unst[:, 0], unst[:, 1], s=10, color="#d62728", marker="x", label="Unstable Fixed Point")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_ylabel("Reactor Temperature $T$ (K)", fontsize=11)
        ax.grid(True, alpha=0.3)

    axes[0].set_title(r"Bifurcation vs. $T_c$")
    axes[1].set_title(r"Bifurcation vs. $U$")
    axes[2].set_title(r"Bifurcation vs. $\tau$")
    axes[0].legend(loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig("bifurcation_diagrams.png", dpi=300)
    plt.show()


# ---------------- 2D Phase Portraits (T vs Conversion) ----------------
def plot_phase_portrait(T_v=350.0, U_v=120.0, tau_v=3600.0, phi_v=0.7):
    M_in_v = phi_v / vM
    S_in_v = (1.0 - phi_v) / vS
    rho_in_v = rho_in + (phi_v - phiM_in) * (rho_M - rho_S)

    ss_list = solve_steady_states(T_v, U_v, tau_v, phi_v)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    # Launch trajectories from diverse initial (T0, conversion X0) states
    T_inits = [310.0, 340.0, 365.0, 390.0, 420.0, 450.0]
    X_inits = [0.05, 0.35, 0.65, 0.90]

    t_span = (0.0, 8.0 * tau_v)
    t_eval = np.linspace(0.0, 8.0 * tau_v, 1500)

    for T0 in T_inits:
        for X0 in X_inits:
            M0 = (1.0 - X0) * M_in_v
            # Estimate consistent density & solvent for initial mixture
            phi_m0 = vM * M0
            phi_s0 = (1.0 - phi_v) * (1.0 - X0 * (1.0 - rho_M / rho_P))
            S0 = max(phi_s0 / vS, 0.0)
            p0 = rho_in_v + X0 * (rho_P - rho_M) * phi_v
            I0 = I_in * (1.0 - 0.5 * X0)

            sol = solve_ivp(
                system, t_span, [T0, p0, M0, I0, S0],
                args=(T_v, U_v, tau_v, phi_v),
                method="Radau", t_eval=t_eval, rtol=1e-7, atol=1e-9
            )

            T_traj = sol.y[0]
            M_traj = sol.y[2]
            X_traj = np.clip(1.0 - M_traj / M_in_v, 0.0, 1.0)

            ax.plot(X_traj, T_traj, color="gray", alpha=0.45, linewidth=1.0)
            # Direction arrow at 15% along trajectory
            idx = 120
            ax.annotate(
                "", xy=(X_traj[idx + 5], T_traj[idx + 5]), xytext=(X_traj[idx], T_traj[idx]),
                arrowprops=dict(arrowstyle="->", color="dimgray", lw=1.1)
            )

    # Plot equilibrium points
    for i, w_ss in enumerate(ss_list):
        is_stable, is_osc, _ = classify_fixed_point(w_ss, T_v, U_v, tau_v, phi_v)
        X_ss = np.clip(1.0 - w_ss[2] / M_in_v, 0.0, 1.0)
        if is_stable:
            ax.scatter(X_ss, w_ss[0], s=110, color="#1f77b4", edgecolor="black", zorder=5,
                       label="Stable Node/Spiral" if i == 0 else "")
        else:
            ax.scatter(X_ss, w_ss[0], s=110, facecolor="white", edgecolor="#d62728", linewidth=2.2, zorder=5,
                       label="Unstable Saddle/Spiral" if i == 1 else "")

    ax.set_xlabel(r"Apparent Monomer Conversion $1 - [M]/[M]_{\mathrm{in}}$", fontsize=11)
    ax.set_ylabel("Reactor Temperature $T$ (K)", fontsize=11)
    ax.set_title(rf"Projected Phase Portrait ($T_c={T_v}$ K, $U={U_v}$ W/m$^2$K, $\tau={tau_v}$ s)", fontsize=12)
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    # Deduplicate legend entries
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax.legend(by_label.values(), by_label.keys(), loc="upper left", frameon=True)

    plt.tight_layout()
    plt.savefig("phase_portrait.png", dpi=300)
    plt.show()


if __name__ == "__main__":
    plot_bifurcation_diagrams()
    plot_phase_portrait(T_v=350.0, U_v=120.0, tau_v=3600.0, phi_v=0.7)
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ---------------- Parameters ----------------
R = 1.987          # cal/(mol K)
f = 0.5

alpha_p, alpha_m, alpha_s = 0.00048, 0.001, 0.001
Tgp, Tgm, Tgs = 387.0, 167.0, 181.0

MW_M, MW_S = 0.1001, 0.0881                 # kg/mol
rho_M, rho_P, rho_S = 940.0, 1190.0, 900.0  # kg/m^3
vM = MW_M / rho_M
vP = MW_M / rho_P
vS = MW_S / rho_S
eps = vM - vP

dH = -5.77e4       # J/mol
cp = 1900.0        # J/(kg K)
U = 165.0          # W/(m^2 K)
A = 6.0            # m^2
Tc = 359.15        # K
T_in = 298.0       # K

I_in = 32.0        # mol/m^3
V0 = 1.0           # m^3


def free_volume(M, S, T):
    phi_m = vM * M
    phi_s = vS * S
    phi_p = max(1.0 - phi_m - phi_s, 0.0)
    Vfp = 0.025 + alpha_p * max(T - Tgp, 0.0)
    Vfm = 0.025 + alpha_m * max(T - Tgm, 0.0)
    Vfs = 0.025 + alpha_s * max(T - Tgs, 0.0)
    return Vfp * phi_p + Vfm * phi_m + Vfs * phi_s


def gt(T, vf):
    if vf > 0.1856 - 2.965e-4 * (T - 273.2):
        return 0.10575 * np.exp(17.15 * vf - 0.01715 * (T - 273.2))
    return 2.3e-6 * np.exp(75.0 * vf)


def gp(T, vf):
    if vf > 0.05:
        return 1.0
    return 7.1e-5 * np.exp(171.53 * vf)


def rate_constants(T, vf):
    k0_p = 4.92e5 * np.exp(-4353.0 / (R * T)) * 1e-3
    k0_t = 9.8e7 * np.exp(-701.0 / (R * T)) * 1e-3
    kp = k0_p * gp(T, vf)
    kt = k0_t * gt(T, vf)
    kd = 1.69e14 * np.exp(-30000.0 / (R * T))
    return kd, kp, kt


def rhs_cstr(t, w, tau, phis, T_c=Tc, U_v=U):
    T, p, M, I, S = w
    Q_in = V0 / tau
    phiM_v = 1.0 - phis
    M_in_v = phiM_v / vM
    S_in_v = phis / vS
    rho_in_v = phiM_v * rho_M + phis * rho_S

    VF = free_volume(M, S, T)
    kd, kp, kt = rate_constants(T, VF)
    RM = kp * np.sqrt(f * kd * max(I, 0.0) / kt) * max(M, 0.0)
    Qout = max(Q_in - eps * RM * V0, 0.0)

    dMdt = (Q_in * M_in_v - Qout * M) / V0 - RM
    dIdt = (Q_in * I_in - Qout * I) / V0 - kd * I
    dSdt = (Q_in * S_in_v - Qout * S) / V0
    dpdt = (rho_in_v * Q_in - p * Qout) / V0
    dTdt = (
        (rho_in_v * Q_in / (V0 * p)) * (T_in - T)
        + (-dH * RM) / (p * cp)
        + (U_v * A * (T_c - T)) / (V0 * p * cp)
    )
    return [dTdt, dpdt, dMdt, dIdt, dSdt]


def run_nonisothermal(tau, phis, T_c=Tc, U_v=U, tend=None, w0=None):
    Q_in = V0 / tau
    phiM_v = 1.0 - phis
    M_in_v = phiM_v / vM

    tend = tend or max(30.0 * tau, 15.0 * 3600.0)
    if w0 is None:
        w0 = [T_c, rho_S, 0.0, 0.0, 1.0 / vS]

    sol = solve_ivp(
        rhs_cstr,
        (0.0, tend),
        w0,
        args=(tau, phis, T_c, U_v),
        method="BDF",
        rtol=1e-8,
        atol=1e-10,
        t_eval=np.linspace(0.0, tend, 1000),
    )

    T, p, M, I, S = sol.y
    RM = np.zeros_like(T)
    for k, (Ti, Mi, Ii, Si) in enumerate(zip(T, M, I, S)):
        kd, kp, kt = rate_constants(Ti, free_volume(Mi, Si, Ti))
        RM[k] = kp * np.sqrt(f * kd * max(Ii, 0.0) / kt) * max(Mi, 0.0)

    Qout = np.maximum(Q_in - eps * RM * V0, 0.0)
    P_conc = np.maximum(1.0 - vM * M - vS * S, 0.0) / vP
    X_eq25 = (Qout * P_conc) / (Q_in * M_in_v)
    return sol.t, X_eq25, T


# ---------------- 2x2 Grid Comparing Different phi_{S,f} ----------------
phis_list = [0.50, 0.40, 0.35, 0.25]
taus_min = np.linspace(5.0, 65.0, 40)

fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True, sharey=True)

for ax, phis_val in zip(axes.flat, phis_list):
    phiM_val = 1.0 - phis_val
    # Hot ignited initial guess scaled to this phi_S
    w0_hot = [435.0, 1080.0, 0.05 * (phiM_val / vM), 0.05 * I_in, (phis_val / vS) * 1.1]

    Xf_min, Xf_max = [], []
    Xb_min, Xb_max = [], []

    for tm in taus_min:
        _, Xf, _ = run_nonisothermal(tm * 60.0, phis_val)
        Xf_min.append(np.min(Xf[-250:]))
        Xf_max.append(np.max(Xf[-250:]))

        _, Xb, _ = run_nonisothermal(tm * 60.0, phis_val, w0=w0_hot)
        Xb_min.append(np.min(Xb[-250:]))
        Xb_max.append(np.max(Xb[-250:]))

    ax.plot(taus_min, Xf_max, "b-", lw=1.8, label="Solvent Startup (Max)")
    ax.plot(taus_min, Xf_min, "b--", lw=1.1, label="Solvent Startup (Min)")
    ax.plot(taus_min, Xb_max, "r-", lw=1.8, label="Ignited Startup (Max)")
    ax.plot(taus_min, Xb_min, "r--", lw=1.1, label="Ignited Startup (Min)")
    ax.fill_between(taus_min, Xf_min, Xf_max, color="blue", alpha=0.12)
    ax.fill_between(taus_min, Xb_min, Xb_max, color="red", alpha=0.12)

    ax.set_title(rf"$\phi_{{S,f}} = {phis_val:.2f}$ ($\phi_{{M,f}} = {phiM_val:.2f}$)", fontsize=11)
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, alpha=0.3)

axes[0, 0].legend(loc="upper left", fontsize=8.5, frameon=True)
fig.supxlabel(r"Residence Time $\theta = V_0 / \dot{Q}_{\mathrm{in}}$ (min)", fontsize=12)
fig.supylabel(r"Asymptotic Conversion $X$ (eq. 25)", fontsize=12)
fig.suptitle(rf"Effect of Solvent Feed Fraction $\phi_{{S,f}}$ on Multiplicity & Oscillations ($T_c = {Tc}$ K)", fontsize=13)
plt.tight_layout()
plt.savefig("phi_comparison_grid.png", dpi=300)
plt.show()


# ---------------- Overlay of Reactor Temperature T vs. Time at Fixed theta = 30 min ----------------
plt.figure(figsize=(8.5, 4.8))
for phis_val in phis_list:
    t_s, _, T_tr = run_nonisothermal(30.0 * 60.0, phis_val)
    plt.plot(t_s / 60.0, T_tr, lw=1.8, label=rf"$\phi_{{S,f}} = {phis_val:.2f}$ ($\phi_{{M,f}} = {1-phis_val:.2f}$)")

plt.axhline(Tc, color="black", linestyle="--", lw=1.0, label=rf"$T_c = {Tc:.2f}$ K")
plt.xlabel("Time (min)", fontsize=11)
plt.ylabel(r"Reactor Temperature $T$ (K)", fontsize=11)
plt.title(r"Transient Thermal Response Across Feed Compositions ($\theta = 30$ min)", fontsize=12)
plt.legend(frameon=True)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("phi_transient_T.png", dpi=300)
plt.show()
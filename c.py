import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ---------------- Parameters ----------------
R = 1.987   # cal/(mol K)
f = 0.5     # initiator efficiency, fraction given in paper

alpha_p, alpha_m, alpha_s = 0.00048, 0.001, 0.001  # free volume expansion coefficients
Tgp, Tgm, Tgs = 387.0, 167.0, 181.0                # glass transition temperatures (K)

# Molar volumes (m^3/mol)
MW_M, MW_S = 0.1001, 0.0881          # kg/mol: monomer (MMA) and solvent (EA)
rho_M, rho_P, rho_S = 940.0, 1190.0, 900.0  # kg/m^3
vM = MW_M / rho_M
vP = MW_M / rho_P
vS = MW_S / rho_S
eps = vM - vP  # contraction coefficient

dH = -5.77e4      # J/mol, fixed constant (could vary with T in the future)
cp = 1900.0       # J/(kg K)
rho_in = 921.0    # kg/m^3 (NOTE: feed density computed in system() is 928; see review notes)
U = 120           # W/(m^2 K)
A = 6             # m^2
T_in = 298        # K

# ---------- New jacket parameters (ASSUMED values: replace with real data) ----------
rho_j = 1000.0    # kg/m^3  (water)
cp_j = 4184.0     # J/(kg K)
V_j = 0.2         # m^3     jacket volume (assumed)
F_j = 0.002       # m^3/s   coolant flow (assumed; V_j/F_j = 100 s)
Tj_in = 343.4     # K       coolant inlet temperature (replaces the old constant Tc)

# Feed
phiM_in = 0.7
M_in = phiM_in / vM
S_in = (1 - phiM_in) / vS
I_in = 32.0       # mol/m^3 (0.032 mol/L)

tau = 3600        # s residence time
V0 = 1.0          # m^3
Q_in = V0 / tau   # m^3/s


# -----------------------------------------------------------------------------------
def rate_constants(T, vf):
    k0_p = 4.92e5 * np.exp(-4353 / (R * T)) * 1e-3  # converting to SI
    k0_t = 9.8e7 * np.exp(-701 / (R * T)) * 1e-3    # converting to SI

    kp = k0_p * gp(T, vf)
    kt = k0_t * gt(T, vf)
    kd = 1.69e14 * np.exp(-30000 / (R * T))
    return kd, kp, kt


# gel effect part ---------------------------------------------------------------------
def free_volume(M, S, T):
    phi_m = vM * M
    phi_s = vS * S
    phi_p = 1.0 - phi_m - phi_s

    Vfp = .025 + alpha_p * max(T - Tgp, 0.0)
    Vfm = .025 + alpha_m * max(T - Tgm, 0.0)
    Vfs = .025 + alpha_s * max(T - Tgs, 0.0)
    return Vfp * phi_p + Vfm * phi_m + Vfs * phi_s


def gt(T, vf):
    if vf > .1856 - 2.965e-4 * (T - 273.2):
        return .10575 * np.exp(17.15 * vf - .01715 * (T - 273.2))
    else:
        return 2.3e-6 * np.exp(75 * vf)


def gp(T, vf):
    if vf > .05:
        return 1
    else:
        return 7.1e-5 * np.exp(171.53 * vf)


# ---------------------------------------------------------------------
# ODE system: states w = [T, rho, M, I, S, Tj]
def system(t, w, Tj_in_v=Tj_in, U_v=U, tau_v=tau, phiM_v=phiM_in, F_j_v=F_j):

    T, p, M, I, S, Tj = w
    Q_in_v = V0 / tau_v
    M_in_v = phiM_v / vM
    S_in_v = (1.0 - phiM_v) / vS
    rho_in_v = phiM_v * rho_M + (1.0 - phiM_v) * rho_S
    VF = free_volume(M, S, T)

    # kinetic constants
    kd, kp, kt = rate_constants(T, VF)

    RM = (kp * (f * kd * I / kt) ** 0.5) * M
    Qout = max(Q_in_v - RM * eps * V0, 0)  # clipped so outflow is never negative

    dMdt = (Q_in_v * M_in_v - Qout * M) / V0 - RM
    dIdt = (Q_in_v * I_in - Qout * I) / V0 - kd * I
    dSdt = (Q_in_v * S_in_v - Qout * S) / V0
    dpdt = (rho_in_v * Q_in_v - p * Qout) / V0

    # reactor energy balance (heat exchange now uses the jacket state Tj)
    dTdt = (rho_in_v * Q_in_v / (V0 * p)) * (T_in - T) \
        + (-dH * RM) / (p * cp) \
        + U_v * A * (Tj - T) / (V0 * p * cp)

    # jacket energy balance
    dTjdt = (F_j_v / V_j) * (Tj_in_v - Tj) + U_v * A * (T - Tj) / (rho_j * cp_j * V_j)

    return [dTdt, dpdt, dMdt, dIdt, dSdt, dTjdt]


# Jacobian / stability ##########################################################
def Jacobian(w, Tj_in_v, U_v, tau_v, phiM_v, F_j_v=F_j):
    step = 1e-8
    w = np.asarray(w, dtype=float)
    J = np.zeros((len(w), len(w)))

    for k in range(len(w)):
        dw = np.zeros(len(w))
        h = step * max(abs(w[k]), 1)
        dw[k] = h
        f_forward = np.asarray(system(0, w + dw, Tj_in_v, U_v, tau_v, phiM_v, F_j_v), dtype=float)
        f_back = np.asarray(system(0, w - dw, Tj_in_v, U_v, tau_v, phiM_v, F_j_v), dtype=float)
        J[:, k] = (f_forward - f_back) / (2 * h)
    return J


# Numerical simulation ##########################################################
if __name__ == "__main__":
    x0 = [T_in, rho_in, M_in, I_in, S_in, Tj_in]  # jacket starts at its inlet temperature
    tau_values = [0.5 * 3600, 1.0 * 3600, 2.0 * 3600, 3.5 * 3600, 5.0 * 3600]
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(8.5, 10), sharex=True)

    for tau_v in tau_values:
        sol = solve_ivp(lambda t, w: system(t, w, tau_v=tau_v), (0, 10 * 3600), x0,
                        method="BDF", rtol=1e-7)
        t_hr = sol.t / 3600  # hours
        T_t = sol.y[0]
        rho_t = sol.y[1]
        conv_t = 1 - sol.y[2] / M_in
        Tj_t = sol.y[5]
        lbl = rf"$\tau ={tau_v/3600:.1f}\ \mathrm{{hr}}$"
        ax1.plot(t_hr, conv_t, label=lbl)  # conversion
        ax2.plot(t_hr, T_t, label=lbl)     # reactor temperature
        ax3.plot(t_hr, rho_t, label=lbl)   # density
        ax4.plot(t_hr, Tj_t, label=lbl)    # jacket temperature

    ax1.set_ylabel("Conversion of MMA")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)
    ax2.set_ylabel(r"Reactor Temperature $T$ ($\mathrm{K}$)")
    ax2.grid(True, alpha=0.3)
    ax3.set_ylabel(r"Mixture Density $\rho$ ($\mathrm{kg\,m^{-3}}$)")
    ax3.grid(True, alpha=0.3)
    ax4.set_xlabel(r"Time $t$ (Hours)")
    ax4.set_ylabel(r"Jacket Temperature $T_j$ ($\mathrm{K}$)")
    ax4.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
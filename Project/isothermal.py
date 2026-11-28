import numpy as np
from scipy.integrate import solve_ivp
R=1.987; f=0.5
alpha_p,alpha_m,alpha_s=0.00048,0.001,0.001
Tgp,Tgm,Tgs=387.0,167.0,181.0
MW_M,MW_S=0.1001,0.0881
rho_M,rho_P,rho_S=940.,1190.,900.
vM,vP,vS=MW_M/rho_M,MW_M/rho_P,MW_S/rho_S
eps=vM-vP
I_in=32.0; V=1.0
def vf_(M,S,T):
    pm=vM*M; ps=vS*S; pp=max(1-pm-ps,0)
    return (0.025+alpha_p*max(T-Tgp,0))*pp+(0.025+alpha_m*max(T-Tgm,0))*pm+(0.025+alpha_s*max(T-Tgs,0))*ps
def gt(T,v):
    return .10575*np.exp(17.15*v-.01715*(T-273.2)) if v>.1856-2.965e-4*(T-273.2) else 2.3e-6*np.exp(75*v)
def gp(T,v): return 1.0 if v>.05 else 7.1e-5*np.exp(171.53*v)
def RMf(T,M,I,S,two):
    v=vf_(M,S,T)
    kd=1.69e14*np.exp(-30000/(R*T)); kp=4.92e5*np.exp(-4353/(R*T))*1e-3*gp(T,v); kt=9.8e7*np.exp(-701/(R*T))*1e-3*gt(T,v)
    return kp*np.sqrt((2 if two else 1)*f*kd*max(I,0)/kt)*M
def run(tau,T,phis,two=True,tend=None):
    Q=V/tau; Min=(1-phis)/vM; Sin=phis/vS
    def rhs(t,w):
        M,I,S=w; RM=RMf(T,M,I,S,two); Qo=Q-eps*RM*V
        kd=1.69e14*np.exp(-30000/(R*T))
        return [(Q*Min-Qo*M)/V-RM,(Q*I_in-Qo*I)/V-kd*I,(Q*Sin-Qo*S)/V]
    tend=tend or max(25*tau,12*3600)
    s=solve_ivp(rhs,(0,tend),[0,0,1/vS],method="BDF",rtol=1e-8,atol=1e-10,t_eval=np.linspace(0,tend,600))
    M,I,S=s.y; RM=np.array([RMf(T,a,b,c,two) for a,b,c in zip(M,I,S)]); Qo=Q-eps*RM*V
    pp=np.maximum(1-vM*M-vS*S,0)/vP
    return s.t,Qo*pp/(Q*Min)      # polymer-flux based conversion (paper eq. 25)

# ---- Paper conditions (Schmidt & Ray 1981): isothermal, T ~ 82-86 C, reactor starts full of pure solvent ----
import matplotlib.pyplot as plt
T_R = 359.15          # K (86 C, Fig. 3)
taus = np.arange(5, 61, 2.5)
plt.figure()
for phis in (.5,0.45, 0.4, 0.35,.3):
    X = [run(tm*60, T_R, phis)[1][-1] for tm in taus]
    plt.plot(taus, X, "-", label=rf"$\phi_{{S,f}}={phis}$")
plt.xlabel(r"Residence time $\theta=V/q_f$ (min)")
plt.ylabel("Steady-state conversion (from pure-solvent start)")
plt.legend()

plt.figure()
t, x = run(30*60, T_R, 0.4)
plt.plot(t/60, x); plt.xlabel("Time (min)"); plt.ylabel("Conversion x (eq. 25)")
plt.show()
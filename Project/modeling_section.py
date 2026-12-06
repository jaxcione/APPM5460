import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
import sympy as sp


# ---------------- Parameters ----------------
R=1.987  #R in cal/molK
f=0.5 #fraction given in paper

alpha_p,alpha_m,alpha_s=0.00048,0.001,0.001 #free volumne
Tgp,Tgm,Tgs=387.0,167.0,181.0 #glass transition

#Molar volumes (m^3/mol) 
MW_M,MW_S=0.1001,0.0881 # kg/mol molecular weight of monomer (MMA) and solvent (EA)
rho_M,rho_P,rho_S=940.0,1190.0,900.0  # kg/m^3
vM=MW_M/rho_M
vP=MW_M/rho_P          
vS=MW_S/rho_S
eps=vM-vP  #contraction coefficient


dH=-5.77e4 #J/mol a fixed constant. Maybe we can have it vary with T as well in the future 
cp=1900.0#J/(kg K)
U=120 # W/(m^2 K)
A=6 #m^2
Tc=343.0+.09#K
T_in=298 #K

# Feed
phiM_in=0.7
M_in=phiM_in/vM
S_in=(1-phiM_in)/vS
I_in=32.0 #mol/m^3 (0.032 mol/L)
rho_in = phiM_in * rho_M + (1.0 - phiM_in) * rho_S

tau=3600 #s residence time
V0=1.0 #m^3
Q_in=V0/tau # m^3

#-----------------------------------------------------------------------------------------------------

def rate_constants(T,vf):
    
    k0_p=4.92E5*np.exp(-4353/(R*T))*1E-3 #converting to SI
    k0_t=9.8E7*np.exp(-701/(R*T))*1E-3 #convering to SI

    kp=k0_p*gp(T,vf)
    kt=k0_t*gt(T,vf)
    kd=1.69E14*np.exp(-30000/(R*T))

    return kd,kp,kt

# def dh(T):
#     return -5.77E4+cp*(T-T_in)


#gel effect part---------------------------------------------------------------------
def free_volume(M, S, T):
    phi_m=vM*M
    phi_s=vS*S
    phi_p=1.0-phi_m-phi_s    
   
    Vfp=.025+alpha_p*(T-Tgp)
    Vfm=.025+alpha_m*(T-Tgm)
    Vfs=.025+alpha_s*(T-Tgs)
    return Vfp*phi_p+Vfm*phi_m+Vfs*phi_s #returning the free volume


def gt(T,vf):
    if vf>.1856-2.965E-4*(T-273.2):
       return .10575*np.exp(17.15*vf-.01715*(T-273.2))
    else:
        return 2.3E-6*np.exp(75*vf)
    
def gp(T,vf):
    if vf>.05:
       return 1
    else:
        return 7.1E-5*np.exp(171.53*vf)

#---------------------------------------------------------------------

#ode system
def system(t,w,T_v=Tc,U_v=U,tau_v=tau,phiM_v=phiM_in):
 
    T,p,M,I,S=w
    Q_in_v=V0/tau_v
    M_in_v=phiM_v/vM
    S_in_v=(1.0-phiM_v)/vS
    rho_in_v =phiM_v*rho_M+(1.0-phiM_v)*rho_S
    VF=free_volume(M,S,T)
    # DH=dh(T)

    #kinetic constants
    kd,kp,kt=rate_constants(T,VF)

    
    RM=(kp*(f*kd*I/kt)**0.5)*M
    Qout=(Q_in_v-RM*eps*V0) #clipping out flow so we dont get neg values
    # dVRdt = Q_in - Qout - eps*RM*V0  #should be zero 
    
    dMdt=(Q_in_v*M_in_v-Qout*M)/V0-RM
    dIdt=((Q_in_v*I_in-Qout*I)/V0)-kd*I
    dSdt=1/V0*(Q_in_v*S_in_v-Qout*S)
    dpdt=1/V0*(rho_in_v*Q_in_v-p*Qout)
    dTdt= (rho_in_v*Q_in_v/(V0*p))*(T_in-T)+(-dH*RM)/(p*cp)+(U_v*A*(T_v-T))/(V0*p*cp) #substituted rho in btw

    return [dTdt,dpdt,dMdt,dIdt,dSdt]


#Jacobian/Stabiity ##########################################################################################
def Jacobian(w,T_v,U_v,tau_v,phiM_v):
    step=1E-8
    w=np.asarray(w,dtype=float)
    J=np.zeros((len(w),len(w)))

    for k in range(len(w)):
        dw = np.zeros(len(w))
        h=step*max(abs(w[k]),1)
        dw[k]=h
        f_foward=np.asarray(system(0,w+dw,T_v,U_v,tau_v,phiM_v),dtype=float)
        f_back=np.asarray(system(0,w-dw,T_v,U_v,tau_v,phiM_v),dtype=float)
        avg=(f_foward-f_back)/(2*h)
        J[:,k]=avg
    return J




#Numerical Simulation#################################################################################
x0 = [T_in,rho_in,M_in,I_in,S_in]
tau_values = [1.0*3600,2.0*3600,3.5*3600,5.0*3600]
fig,(ax1,ax2,ax3)=plt.subplots(3,1,figsize=(8.5,8),sharex=True)

for tau_v in tau_values:
    sol =solve_ivp(lambda t,w:system(t, w, tau_v=tau_v),(0,11*3600),x0,method="BDF",rtol=1e-7)
    t_hr=sol.t/ 3600 #converting to hours
    T_t=sol.y[0]
    rho_t=sol.y[1]
    conv_t=1-sol.y[2]/M_in
    lbl = rf"$\tau ={tau_v/3600:.1f}\ \mathrm{{hr}}$"
    ax1.plot(t_hr,conv_t, label=lbl) #conversion
    ax2.plot(t_hr,T_t, label=lbl) #temeprature
    ax3.plot(t_hr,rho_t, label=lbl) #density 

ax1.set_ylabel("Conversion of MMA")
ax1.legend(loc="best")
ax1.grid(True, alpha=0.3)
ax2.set_ylabel(r"Reactor Temperature $T$ ($\mathrm{K}$)")
ax2.grid(True, alpha=0.3)
ax3.set_xlabel(r"Time $t$ (Hours)")
ax3.set_ylabel(r"Mixture Density $\rho$ ($\mathrm{kg\,m^{-3}}$)")
ax3.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
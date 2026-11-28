import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve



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
rho_in=921.0 #kg/m^3
U=120 # W/(m^2 K)
A=6 #m^2
Tc=360 #K
T_in=298 #K

# Feed
phiM_in=0.7
M_in=phiM_in/vM
S_in=(1-phiM_in)/vS
I_in=32.0 #mol/m^3 (0.032 mol/L)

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
   
    Vfp=.025+alpha_p*max(T-Tgp, 0.0)
    Vfm=.025+alpha_m*max(T-Tgm, 0.0)
    Vfs=.025+alpha_s*max(T-Tgs, 0.0)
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

def system(t,w):
 
    T,p,M,I,S=w
    VF=free_volume(M,S,T)
    # DH=dh(T)

    #kinetic constants
    kd,kp,kt=rate_constants(T,VF)

    
    RM=(kp*(f*kd*I/kt)**0.5)*M
    Qout=max(Q_in-RM*eps*V0,0) #clipping out flow so we dont get neg values
    # dVRdt = Q_in - Qout - eps*RM*V0  #should be zero 
    
    dMdt=(Q_in*M_in-Qout*M)/V0-RM
    dIdt=((Q_in*I_in-Qout*I)/V0)-kd*I
    dSdt=1/V0*(Q_in*S_in-Qout*S)
    dpdt=1/V0*(rho_in*Q_in-p*Qout)
    dTdt=(1.0/(V0*p))*(T_in*rho_in*Q_in-T*Qout*p+(-dH*RM*V0+U*A*(Tc-T))/cp)-(T/p)*dpdt

    return [dTdt,dpdt,dMdt,dIdt,dSdt]

#Numerical Simulation#################################################################################

#conversion plot

x0=[T_in,rho_in,M_in,I_in,S_in]
tau_iter=np.linspace(1/2*3600,5*3600,3000) #30 min to 5 hours
conversion_SS=[]

t_span=(0,36000) #10 hours
t_eval = np.linspace(0.0,10*tau,3000)
sol=solve_ivp(system,y0=x0,t_eval=t_eval,t_span=t_span,method="BDF",rtol=1E-8)

T1,p1,M1,I1,S1=sol.y
conversion=1-(M1/M_in)


plt.plot(tau_iter, conversion,label=r"Conversion of MMA versus residence time $\tau = V_R/\dot{Q}_{in}$")
plt.xlabel("Residence Time")
plt.ylabel("Conversion of MMA")
plt.legend()
plt.show()


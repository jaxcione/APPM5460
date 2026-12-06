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
Tc=315 #K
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

def feed_fracs(phi):
    M_c=phi/vM
    S_c=(1-phi)/vS
    rho_c_linearized=rho_in+(phi-phiM_in)*(rho_M - rho_S)
    return M_c,S_c,rho_c_linearized

def rate_constants(T,vf):
    
    k0_p=4.92E5*np.exp(-4353/(R*T))*1E-3 #converting to SI
    k0_t=9.8E7*np.exp(-701/(R*T))*1E-3 #convering to SI

    kp=k0_p*gp(T,vf)
    kt=k0_t*gt(T,vf)
    kd=1.69E14*np.exp(-30000/(R*T))

    return kd,kp,kt

def conversion(w,phi):
    T,p,M,I,S=w
    M_in2=feed_fracs(phi)[0]
    VF=free_volume(M,S,T)
    kd,kp,kt=rate_constants(T,VF)
    RM=(kp*(f*kd*I/kt)**0.5)*M
    Qout=max(Q_in-RM*eps*V0,0.0)
    return 1.0-(Qout*M)/(Q_in*M_in2)
    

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
    Qout=max(Q_in_v-RM*eps*V0,0) #clipping out flow so we dont get neg values
    # dVRdt = Q_in - Qout - eps*RM*V0  #should be zero 
    
    dMdt=(Q_in_v*M_in_v-Qout*M)/V0-RM
    dIdt=((Q_in_v*I_in-Qout*I)/V0)-kd*I
    dSdt=1/V0*(Q_in_v*S_in_v-Qout*S)
    dpdt=1/V0*(rho_in_v*Q_in_v-p*Qout)
    dTdt= (rho_in_v*Q_in_v/(V0*p))*(T_in-T)+(-dH*RM)/(p*cp)+(U_v*A*(T_v-T))/(V0*p*cp) #substituted rho in btw

    return [dTdt,dpdt,dMdt,dIdt,dSdt]


#Jacobian/Stabiity ##########################################################################################
def Jacobian(w,T_v,U_v,tau_v,phiM_v):
    step=1E-6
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




#Numerical Simulation,phase portraits#################################################################################

plt.figure(figsize=(8,5))

def Init_state(x0,T0,phi):
    M_c,S_c,rho_c=feed_fracs(phi)
    sh=1.0-eps*M_c*x0
    M0,S0=(1.0-x0)*M_c/sh,S_c/sh
    P0=(1.0-vM*M0-vS*S0)/vP
    rho0=MW_M*(M0+P0)+MW_S*S0
    kd0=1.69E14*np.exp(-30000.0/(R*T0))
    I0=Q_in*I_in/(max(Q_in*sh,0.0)+kd0*V0)
    return np.array([T0,rho0,M0,I0,S0])

#initial condition conversion(X0) and T0(T_in)
IC_X_T=[(0,298),(.05,340),(.10,365),(.15,385),(.25,330.0),(.30,360.0),(.40,340),(.50,320),(.65,310.0),(.80,330),(.90,350),(.95,430)]

t_span=(0,15*tau)
t_eval=np.linspace(0,15*tau,4000)

for x0,T0 in IC_X_T:
    w_vec=Init_state(x0,T0,phiM_in)
    sol=solve_ivp(system,t_span,y0=w_vec,args=(Tc,U,tau,phiM_in),method="BDF",t_eval=t_eval,rtol=1e-7)
    T_t=sol.y[0]
    X_t=np.array([conversion(sol.y[:,k],phiM_in) for k in range(sol.y.shape[1])])
    
    is_hot=T_t[-1]>360
    if is_hot:
        col='red'
    else:
        col='blue'
        
    #plotting arrow head
    mid=min(80,len(X_t)-2)
    plt.annotate("",xy=(X_t[mid+1],T_t[mid+1]),xytext=(X_t[mid],T_t[mid]),arrowprops=dict(arrowstyle="->",color=col,lw=1.5))
        
    plt.plot(X_t, T_t,color=col,alpha=0.65,lw=1.5)
    plt.plot(X_t[0],T_t[0],'o',color=col,ms=4)
    
plt.xlabel("Monomer Conversion X")
plt.ylabel("Reactor Temperature T(K)")
plt.title(r'Reactor Temperature versus Conversion ($\phi=.7$,$T_c=315 K$, $\tau=3600$)')
plt.tight_layout()
plt.show()
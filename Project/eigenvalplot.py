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

U=165 # W/(m^2 K)
A=6 #m^2
Tc=380 #K
T_in=298 #K

# Feed
phiM_in=0.8
M_in=phiM_in/vM
S_in=(1-phiM_in)/vS
I_in=32.0 #mol/m^3 (0.032 mol/L)
rho_in = phiM_in * rho_M + (1.0 - phiM_in) * rho_S

tau=5400 #s residence time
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


#solving for where we have steady state solution or when F=0. Here i use f solve to calcualte that with random conversion guesses
def F_SS(T_v=Tc,U_v=U,tau_v=tau,phi_v=phiM_in,I_in_v=I_in,T_in_v=T_in,prev_sol=None):
    M_in_v=phi_v/vM
    S_in_v=max((1-phi_v)/vS,1)
    rho_in_v=rho_in+(phi_v-phiM_in)*(rho_M-rho_S)

    DT_ad=(-dH*M_in_v)/(rho_in_v*cp) #adiabatic temperature rise. This is the max amount of temperature the reactor can go to
    T_low=min(T_in_v,T_v)
    T_high=max(T_in_v,T_v)+DT_ad

    w_scale=np.array([max(T_high, 400.0),rho_P,max(M_in_v, 100.0),max(I_in_v, 1.0), S_in_v])
    guesses=[]
    arr=[.01,.1,.25,.4,.55,.7,.82,.92,.97,.998] #just some random values of conversion we can go over

    for X in arr:
        Temp_guess=T_low+X*(T_high-T_low) #linear temp guess
        rho_guess=rho_in_v+X*(rho_P-rho_in_v)
        Monomer_guess=(1.0-X)*M_in_v
        Init_guess=(1.0-0.8*X)*I_in_v
        Solvent_guess=S_in_v*(1.0+eps*X* M_in_v)
        guesses.append(np.array([Temp_guess,rho_guess,Monomer_guess,Init_guess,Solvent_guess]))
    if prev_sol:
        guesses=list(prev_sol)+guesses #adding new to our guesses

    unique=[]

    for k in guesses:
        sol_scaled,_,ier,_=fsolve(lambda s:system(0,s*w_scale,T_v,U_v,tau_v,phi_v),k/w_scale,xtol=1E-10,full_output=True)
        w_ss=sol_scaled*w_scale

        if ier!=1 or np.any(w_ss<0):
            continue
        if w_ss[0]<250 or w_ss[0]>(T_high+50):
            continue
        if np.linalg.norm(system(0,w_ss,T_v,U_v,tau_v,phi_v))>1E-6:
            continue
        if not any(np.linalg.norm((w_ss - u) / w_scale)<1e-4 for u in unique):
            unique.append(w_ss)
    unique.sort(key=lambda y:y[0])
    return unique 




#Plotting Eigenvals#################################################################################

U_base=120
Tc_base=330
tau_base=3600

# we chose these variables because they impact our system the most
sweeps=[
    ("Tc",np.linspace(290,420,250),r"Jacket Temperature $T_c$ ($\mathrm{K}$)"),
    ("U",np.linspace(35,270,250),r"Heat Transfer Coefficient $U$ ($\mathrm{W\,m^{-2}\,K^{-1}}$)"),
    ("tau",np.linspace(1800,18000,250),r"Residence Time $\tau$ (Hours)"),
    ("phiM",np.linspace(.10,.90,250),r"Feed Monomer Volume Fraction $\phi_{M,\mathrm{in}}$"),
]

for name,vec,xlabel in sweeps:
    data={k:{"x":[],"T":[],"re":[],"im":[]} for k in ("stable","saddle","Unstable Focus")}
    prev_ss=[]

    for val in vec:
        T_v=val if name=="Tc" else Tc_base
        U_v=val if name=="U" else U_base
        tau_v=val if name=="tau" else tau_base
        phi_v=val if name=="phiM" else phiM_in

        ss_list=F_SS(T_v,U_v,tau_v,phi_v,prev_sol=prev_ss)
        prev_ss=ss_list
        x_plot=val/3600 if name=="tau" else val

        for w_ss in ss_list:
            eigs=np.linalg.eigvals(Jacobian(w_ss,T_v,U_v,tau_v,phi_v))
            idx=np.argmax(np.real(eigs))
            lead=eigs[idx]
            max_re,lead_im=float(np.real(lead)),float(abs(np.imag(lead)))

            if max_re<=0.0:
                cat="stable"
            elif lead_im>1e-7:
                cat="Unstable Focus"
            else:
                cat="saddle"

            data[cat]["x"].append(x_plot)
            data[cat]["T"].append(w_ss[0])
            data[cat]["re"].append(max_re)
            data[cat]["im"].append(lead_im)

    fig,(ax1,ax2)=plt.subplots(2,1,figsize=(8.5,6.5),sharex=True)

    styles=[
        ("stable","tab:purple","Stable(Re<0)"),
        ("saddle","tab:red","Unstable:(Re>0,Im =0)"),
        ("Unstable Focus","tab:orange","Unstable Focus (Re>0, Im != 0)"),
    ]

    for key,color,label in styles:
        ax1.scatter(data[key]["x"],data[key]["T"],s=10,color=color,label=label)
        ax2.scatter(data[key]["x"],data[key]["re"],s=10,color=color,label=label)

    ax1.set_ylabel(r"Steady-State Temp $T_{\mathrm{ss}}$ ($\mathrm{K}$)")
    ax1.set_title(f"Steady-State Multiplicity & Leading Eigenvalue vs. {name}")
    ax1.legend(loc="best",fontsize=8.5)
    ax1.grid(True,alpha=0.3)

    ax2.axhline(0.0,color="black",linestyle="--",lw=1.0)
    ax2.set_xlabel(xlabel)
    ax2.set_ylabel(r"$\max\operatorname{Re}(\lambda)$ ($\mathrm{s}^{-1}$)")
    ax2.set_ylim(-0.015,0.025) #near y=0
    ax2.grid(True,alpha=0.3)

    plt.tight_layout()
    plt.show()

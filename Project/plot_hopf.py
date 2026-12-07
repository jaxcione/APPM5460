import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve
from scipy.optimize import brentq
import sympy as sp
from scipy.optimize import least_squares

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
U=300 # W/(m^2 K)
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
def system(t,w,T_v=Tc):

    T,p,M,I,S=w
    Q_in_v=V0/tau
    M_in_v=phiM_in/vM
    S_in_v=(1.0-phiM_in)/vS
    rho_in_v =phiM_in*rho_M+(1.0-phiM_in)*rho_S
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
    dTdt= (rho_in_v*Q_in_v/(V0*p))*(T_in-T)+(-dH*RM)/(p*cp)+(U*A*(T_v-T))/(V0*p*cp) #substituted rho in btw

    return [dTdt,dpdt,dMdt,dIdt,dSdt]


#Jacobian/Stabiity ##########################################################################################
def Jacobian(w,T_v):
    step=1E-8
    w=np.asarray(w,dtype=float)
    J=np.zeros((len(w),len(w)))

    for k in range(len(w)):
        dw = np.zeros(len(w))
        h=step*max(abs(w[k]),1)
        dw[k]=h
        f_foward=np.asarray(system(0,w+dw,T_v),dtype=float) 
        f_back=np.asarray(system(0,w-dw,T_v),dtype=float)
        avg=(f_foward-f_back)/(2*h) 
        J[:,k]=avg
    return J

#scaling ###################################################################################################
w_scale=np.array([400,1000,300,1,3000])#scaling our variables to make the solver stable
fscale=np.array([1E-2,1E-1,1E-1,1E-3,1E-1]) #scaling our func to make solver stable
Atol=1E-10*w_scale #tolerance for ode

#getting  SS##########################################################################################

def sol_ss(T_v,w0):
    res=least_squares(lambda s:np.asarray(system(0.0,s*w_scale,T_v))/fscale,w0/w_scale,bounds=(1e-12, np.inf),ftol=1e-12,xtol=1e-12)#residuals
    return res.x*w_scale



#Numerical Simulation#################################################################################

def find_domain(T_c_domain=np.linspace(270,380,400)):
    X_guess=.9
    Qr=1-eps*X_guess*M_in #setting our Qr to be initial at feed 
    w_current=np.array([346,rho_in/Qr,(1-X_guess)*(M_in/Qr),I_in/Qr,S_in/Qr])
    prev_TC=None #previous temperature where we found a hopf
    prev_RE=None #previous real part of eigen

    for TC in T_c_domain:
        w_current=sol_ss(TC,w_current)
        lam=np.linalg.eigvals(Jacobian(w_current,TC))
        compare=lam[lam.imag>1E-6]#checking if we have imag eigenvals if we do we are in hopf region

        if len(compare)==0: #if our length is zero we havent found any 
            prev_TC,prev_RE=None,None
            continue

        real_lam=float(compare[np.argmax(compare.real)].real)

        if prev_RE is not None and (prev_RE*real_lam<=0):
            return(prev_TC,float(TC)) #returning our thing

        prev_TC,prev_RE=float(TC),real_lam


def hopf(Tc_domain=None):

    if Tc_domain is None:
        minV,maxV=find_domain()
        Tc_initial=1/2*(minV+maxV)
    
    
    X_guess=.9
    Qr=1-eps*X_guess*M_in
    w_guess=np.array([346,rho_in/Qr,(1-X_guess)*(M_in/Qr),I_in/Qr,S_in/Qr])

    def get_complex_eigen(w,T_v):
        lam,V=np.linalg.eig(Jacobian(w,T_v)) #getting the eigen vals and vectors
        index=np.where(lam.imag>1E-6)[0] #finding the index of the complex eigen vals
        if len(index)==0:
            raise ValueError("No complex eigenvals found")

        best=index[np.argmax(lam.real[index])]
        return lam[best].real,lam[best].imag,V[:,best] #returning the real and imag part of our eigen value and its eigen vector

    def equation(x):
        w=x[:5]*w_scale #scaling our variables
        T_v=x[5]*400 #scaling our temp
        ss_res=np.array(system(0,w,T_v))/fscale #ss residuals
        real_lam=get_complex_eigen(w,T_v)[0]
        return np.append(ss_res,real_lam/1E-3) 

    x0=np.append(w_guess/w_scale,Tc_initial/400)
    x_sol=fsolve(equation,x0,xtol=1E-10) #solving for the ss of the real part of our eigen val

    w_sol=x_sol[:5]*w_scale
    T_sol=x_sol[5]*400
    lam_0=get_complex_eigen(w_sol,T_sol)[1]
    vec_0=get_complex_eigen(w_sol,T_sol)[2]

    return T_sol,w_sol,lam_0,vec_0




def plot_cycle(T_sol,w_sol,Tc_cycle=306.4,Amplitude_scale=4.0): #plotting it .2 degrees C above our Hopf point 
    w_ss=w_sol.copy()
    n_steps=max(2,int(round(abs(Tc_cycle-T_sol)/0.05)))

    for T_step in np.linspace(T_sol,Tc_cycle,n_steps):
        w_ss=sol_ss(T_step,w_ss) #getting the ss for each step

    lam,V=np.linalg.eig(Jacobian(w_ss,Tc_cycle))
    osc=np.where(lam.imag>1E-6)[0] #seeing if there is oscillatory eigenvalues
    index=osc[np.argmax(lam.real[osc])] if len(osc) else np.argmax(lam.imag)
    omega=float(lam[index].imag)
    q=V[:,index] #eigen vec

    v=(q*np.exp(-1j*np.angle(q[0]))).real
    v=v/v[0] #normalize delta_T=1 K

    rhs=lambda t,w:system(t,w,Tc_cycle) #getting rhs of our ode
    X=lambda y:1-y[2]/M_in

    def flow(w0,P): #flow from initial condition to time P
        sol=solve_ivp(rhs,(0.0,P),w0,method="LSODA",rtol=1e-11,atol=Atol)
        return sol.y[:,-1]

    def shoot(u): #this is the returns the difference between the flow and IC of a given period P 
        w0=np.concatenate([[w_ss[0]+Amplitude_scale],np.maximum(u[:4],1e-6)*w_scale[1:]])
        return (flow(w0,max(u[4],0.05)*3600.0)-w0)/w_scale

    guess=w_ss+Amplitude_scale*v #guessing at IC for limit cyckle
    u0=np.append(guess[1:]/w_scale[1:],(2*np.pi/omega)/3600.0) #our guess for period which is 2pi/w
    u_sol=fsolve(shoot,u0,xtol=1e-11)

    w0_cyc=np.concatenate([[w_ss[0]+Amplitude_scale],u_sol[:4]*w_scale[1:]])  #combining our guess for Ic and period
    P_cyc=float(u_sol[4]*3600.0)

    sol_c=solve_ivp(rhs,(0.0,P_cyc),w0_cyc,method="LSODA",rtol=1e-11,atol=Atol,dense_output=True)
    cyc=sol_c.sol(np.linspace(0.0,P_cyc,800))

    fiig,(ax1,ax2)=plt.subplots(1,2,figsize=(10,4))

    for dT,col,lbl in [(-3.0,"green",r"$\Delta T_0$ =-3 K"),(-6.0,"blue",r"$\Delta T_0$=-6 K"),(4.0,"purple",r"$\Delta T_0$ = +4 K")]:
        w_init=w_ss.copy()
        w_init[0]+=dT
        traj=solve_ivp(rhs,(0.0,100.0*3600.0),w_init,method="BDF",rtol=1e-8,atol=Atol,dense_output=True)
        Y=traj.sol(np.linspace(0.0,100.0*3600.0,5000))
        ax1.plot(Y[0],X(Y),color=col,lw=1.0,label=lbl)
        ax2.plot(Y[0],X(Y),color=col,lw=1.0,label=lbl)

    #plotting

    ax1.plot(w_ss[0],X(w_ss),"k*",ms=12,label="steady state")
    ax1.set_xlabel("T(K)")
    ax1.set_ylabel("conversion X")
    ax1.legend(fontsize=8)

    ax2.plot(cyc[0],X(cyc),"r--",lw=2)
    ax2.plot(w_ss[0],X(w_ss),"k*",ms=12)
    ax2.set_xlim(340,360) #where the limit cycle si
    ax2.set_ylim(.8,1)
    ax2.set_xlabel("T(K)")
    ax2.set_ylabel("conversion X")

    plt.tight_layout()
    plt.show()
    
T_hopf,w_hopf,_,_=hopf()
plot_cycle(T_hopf,w_hopf)
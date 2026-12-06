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
Tc=380 #K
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
   
    Vfp=.025+alpha_p*max(T-Tgp,0.0)
    Vfm=.025+alpha_m*max(T-Tgm,0.0)
    Vfs=.025+alpha_s*max(T-Tgs,0.0)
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
def system(t,w,T_v=Tc,phiM_v=phiM_in):
 
    T,p,M,I,S=w
    Q_in_v=V0/tau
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
    dTdt= (rho_in_v*Q_in_v/(V0*p))*(T_in-T)+(-dH*RM)/(p*cp)+(U*A*(T_v-T))/(V0*p*cp) #substituted rho in btw

    return [dTdt,dpdt,dMdt,dIdt,dSdt]


#Jacobian/Stabiity ##########################################################################################

#jacobian boolean version
def Jacobian2(w,T_v,phiM_v): #getting eigenvals
    step=1E-6
    w=np.asarray(w,dtype=float)
    J=np.zeros((len(w),len(w)))

    for k in range(len(w)):
        dw = np.zeros(len(w))
        h=step*max(abs(w[k]),1)
        dw[k]=h
        f_foward=np.asarray(system(0,w+dw,T_v,phiM_v),dtype=float)
        f_back=np.asarray(system(0,w-dw,T_v,phiM_v),dtype=float)
        avg=(f_foward-f_back)/(2*h)
        J[:,k]=avg
    eigenvals=np.linalg.eigvals(J)
    return max(eigenvals.real)<=0 #will return True if its 0 or negative




def F_SS2(T_v=Tc,phi_v=phiM_in):
    M_in_v,S_in_v,rho_in_v=phi_func(phi_v)

    DT_ad=(-dH*M_in_v)/(rho_in_v*cp) #adiabatic temperature rise. This is the max amount of temperature the reactor can go to
    T_low=min(T_in,T_v)
    T_high=max(T_in,T_v)+DT_ad

    w_scale=np.array([max(T_high, 400.0),rho_P,max(M_in_v, 100.0),max(I_in, 1.0), S_in_v])
    guesses=[]
    arr=np.linspace(0.1,.995,40) #just some random values of conversion we can go over

    for X in arr:
        Temp_guess=T_low+X*(T_high-T_low) #linear temp guess
        rho_guess=rho_in_v+X*(rho_P-rho_in_v)
        Monomer_guess=(1.0-X)*M_in_v
        Init_guess=(1.0-0.8*X)*I_in
        Solvent_guess=S_in_v*(1.0+eps*X* M_in_v)
        guesses.append(np.array([Temp_guess,rho_guess,Monomer_guess,Init_guess,Solvent_guess]))
   

    unique=[]

    for k in guesses:
        sol_scaled,_,ier,_=fsolve(lambda s:system(0,s*w_scale,T_v,phi_v),k/w_scale,xtol=1E-10,full_output=True)
        w_ss=sol_scaled*w_scale

        if ier!=1 or np.any(w_ss<0):
            continue
        if w_ss[0]<250 or w_ss[0]>(T_high+50):
            continue
        if np.linalg.norm(system(0,w_ss,T_v,phi_v))>1E-6:
            continue
        if not any(np.linalg.norm((w_ss - u) / w_scale)<1e-4 for u in unique):
            unique.append(w_ss)
    unique.sort(key=lambda y:y[0])
    return unique 





#bifurcation plotting##################################################################

#taking it out of our system funciton just for ease
def phi_func(phix):
    M_in_v=phix/vM
    S_in_v=(1.0-phix)/vS
    rho_in_v =phix*rho_M+(1.0-phix)*rho_S
    
    return M_in_v,S_in_v,rho_in_v
    
    

#organizing our points and plotting stable and unstable sections
def S_curves(ax,points,x_scale,y_scale,color,label=None):
    points_visted=np.zeros(len(points),dtype=bool) #making an array of zeros to determine if we visited this
    ordered=[points[0]] 
    points_visted[0]=True #settignt the first as visited
    
    for _ in range(len(points_visted)-1):
        last_x_val,last_y_val,_=ordered[-1] 
        best_index=-1 #setting to neg will be updated later
        best_dis=np.inf #setting it to infinity then updating in future 
        
        for k in range(len(points_visted)):
            if not points_visted[k]: #if that index is false
                d=((points[k][0]-last_x_val)/x_scale)**2 + ((points[k][1]-last_y_val)/y_scale)**2
                if d<best_dis:
                    best_dis=d #updating best distance
                    best_index=k #best index is now updated 
        points_visted[best_index]=True
        ordered.append(points[best_index])
            
    x_stable=np.array([p[0] for p in ordered ]) #grabbing stable y values
    y_stable=np.array([p[1] for p in ordered]) #grabbing stable x values
    stable=np.array([p[2] for p in ordered],dtype=bool) 
    
    ax.plot(np.where(stable,x_stable,np.nan),np.where(stable, y_stable, np.nan),'-', color=color, lw=2.2,label=label) #stable
    ax.plot(np.where(~stable,x_stable,np.nan),np.where(~stable,y_stable, np.nan),'--', color=color,lw=1.8) #unstable sections
    
fig,ax=plt.subplots(1,3,figsize=(15,5))
Tc_values=np.linspace(240,380,200)
pts_X=[] #(Tc,conversion, stable)
pts_T=[] #(Tc,temperature,stable)

for T_q in Tc_values:
    M_in_v, S_in_v, _=phi_func(phiM_in)
    for k in F_SS2(T_q,phiM_in):
        stable=Jacobian2(k,T_q,phiM_in)
        q_ratio=S_in_v/ k[4] #Q_out / Q_in
        conversion=1.0-(q_ratio*k[2])/M_in_v
        pts_X.append((T_q,conversion,stable))
        pts_T.append((T_q,k[0],stable))
        
S_curves(ax[0], pts_X, x_scale=140.0, y_scale=1,color='blue') #plotting X vs TC
ax[0].set(title=r"Conversion vs. $T_c$ ($\phi_M=.7$)", xlabel="$T_c$(K)", ylabel="Conversion of MMA", xlim=(240, 380))

S_curves(ax[1], pts_T, x_scale=140.0/200,y_scale=1, color='red') #plotting T versus T_C
ax[1].set(title=r"Reactor T vs. $T_c$ ($\phi_M=.7$)", xlabel="$T_c$ (K)",ylabel="Reactor T(K)", xlim=(240, 380))


try_phi=np.linspace(.3,.95,300)
TC_COLOR={310:"orange",320:'purple',330:'green'} #temps and their colors for th eplot 

for tc,color in TC_COLOR.items():
    pts_phi=[] #empty array
    for phi_k in try_phi: #going through the vals in the array
         M_in_v, S_in_v, _=phi_func(phi_k) #was M_in, which left M_in_v stuck at the phi=.7 value
         for k in F_SS2(tc,phi_k): #checking if each point is stable 
                 stable=Jacobian2(k,tc,phi_k)
                 q_ratio=S_in_v/ k[4] #Q_out / Q_in
                 conversion=1.0-(q_ratio*k[2])/M_in_v
                 pts_phi.append((phi_k,conversion,stable))
    S_curves(ax[2],pts_phi,x_scale=0.7,y_scale=1,color=color,label=fr"$T_c$={tc} K")

ax[2].set(title=r"Bifurcation in Feed Fraction", xlabel=r"Feed Monomer Fraction $\phi_{M,in}$", ylabel="Conversion of MMA", xlim=(0.3, 1.0))
ax[2].legend()



plt.tight_layout()
plt.show()


    
    
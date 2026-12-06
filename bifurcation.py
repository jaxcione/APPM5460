import numpy as np
from scipy.integrate import solve_ivp

# ---------------- Parameters (base case) ----------------
R=1.987; f=0.5
alpha_p,alpha_m,alpha_s=0.00048,0.001,0.001
Tgp,Tgm,Tgs=387.0,167.0,181.0
MW_M,MW_S=0.1001,0.0881
rho_M,rho_P,rho_S=940.0,1190.0,900.0
vM=MW_M/rho_M; vP=MW_M/rho_P; vS=MW_S/rho_S
eps=vM-vP
dH=-5.77e4; cp=1900.0; rho_in0=921.0; U=120.0; A=6.0; T_in=298.0
phi0=0.7; I_in=32.0; V0=1.0; tau=3600.0; Q_in=V0/tau

def feed(phi):
    M_in=phi/vM; S_in=(1-phi)/vS
    rho_in=rho_in0+(phi-phi0)*(rho_M-rho_S)     # feed density shifts with composition, = 921 at phi0
    return M_in,S_in,rho_in

# ---------------- Kinetics / gel effect ----------------
def free_volume(M,S,T):
    pm=vM*M; ps=vS*S; pp=1.0-pm-ps
    return ((.025+alpha_p*max(T-Tgp,0))*pp+(.025+alpha_m*max(T-Tgm,0))*pm+(.025+alpha_s*max(T-Tgs,0))*ps)
def gt(T,vf):
    return .10575*np.exp(17.15*vf-.01715*(T-273.2)) if vf>.1856-2.965E-4*(T-273.2) else 2.3E-6*np.exp(75*vf)
def gp(T,vf):
    return 1.0 if vf>.05 else 7.1E-5*np.exp(171.53*vf)
def rate_constants(T,vf):
    kp=4.92E5*np.exp(-4353/(R*T))*1E-3*gp(T,vf)
    kt=9.8E7*np.exp(-701/(R*T))*1E-3*gt(T,vf)
    kd=1.69E14*np.exp(-30000/(R*T))
    return kd,kp,kt

# ---------------- Model (states T, rho, M, I, S), constant volume ----------------
def rhs(w,Tc,phi):
    T,p,M,I,S=w
    M_in,S_in,rho_in=feed(phi)
    kd,kp,kt=rate_constants(T,free_volume(M,S,T))
    RM=kp*(f*kd*I/kt)**0.5*M
    Qout=max(Q_in-RM*eps*V0,0.0)
    return np.array([(rho_in*Q_in*(T_in-T)+(-dH*RM*V0+U*A*(Tc-T))/cp)/(V0*p),
                     (rho_in*Q_in-p*Qout)/V0,
                     (Q_in*M_in-Qout*M)/V0-RM,
                     (Q_in*I_in-Qout*I)/V0-kd*I,
                     (Q_in*S_in-Qout*S)/V0])

# ---------------- Pseudo-arclength continuation ----------------
SC=np.array([300.,1000.,phi0/vM,I_in,(1-phi0)/vS])       # state scales
RS=np.array([100/tau,1000/tau,(phi0/vM)/tau,I_in/tau,((1-phi0)/vS)/tau])  # residual scales

def make(param,fixed):
    """param in {'Tc','phi'}; fixed = value of the other. lam scale = 100 (Tc) or 1 (phi)"""
    ls=100.0 if param=='Tc' else 1.0
    def F(u):
        w=u[:5]*SC; lam=u[5]*ls
        Tc,phi=(lam,fixed) if param=='Tc' else (fixed,lam)
        return rhs(w,Tc,phi)/RS
    return F,ls

def jac(F,u,h=1e-7):
    J=np.zeros((5,6))
    for j in range(6):
        e=np.zeros(6); e[j]=h; J[:,j]=(F(u+e)-F(u-e))/(2*h)
    return J

def stability(param,fixed,w,lam,h=1e-6):
    Tc,phi=(lam,fixed) if param=='Tc' else (fixed,lam)
    J=np.zeros((5,5))
    for j in range(5):
        e=np.zeros(5); e[j]=h*max(abs(w[j]),1.0)
        J[:,j]=(rhs(w+e,Tc,phi)-rhs(w-e,Tc,phi))/(2*e[j])
    ev=np.linalg.eigvals(J); k=np.argmax(ev.real)
    return ev[k].real,abs(ev[k].imag)

def start_state(Tc,phi,x0=None,hours=200):
    M_in,S_in,_=feed(phi)
    x0=x0 if x0 is not None else [T_in,rho_in0,M_in,I_in,S_in]
    s=solve_ivp(lambda t,w:rhs(w,Tc,phi),(0,hours*3600),x0,method="BDF",rtol=1e-9,atol=1e-11)
    return s.y[:,-1]

def continuation(param,fixed,lam0,lam_lo,lam_hi,w0,direction=+1,ds=2e-3,maxpts=6000):
    F,ls=make(param,fixed)
    u=np.append(w0/SC,lam0/ls)
    t=np.linalg.svd(jac(F,u))[2][-1]
    if t[5]*direction<0: t=-t
    out=[]
    for _ in range(maxpts):
        up=u+ds*t; ok=False
        for k in range(25):
            Fv=np.append(F(up),(up-u)@t-ds)
            try: du=np.linalg.solve(np.vstack([jac(F,up),t]),-Fv)
            except np.linalg.LinAlgError: break
            up=up+du
            if np.linalg.norm(du)<1e-11: ok=True; break
        if not ok:
            ds/=2
            if ds<1e-7: break
            continue
        tn=np.linalg.svd(jac(F,up))[2][-1]
        if tn@t<0: tn=-tn
        u=up; t=tn
        w=u[:5]*SC; lam=u[5]*ls
        re,im=stability(param,fixed,w,lam)
        out.append([lam,w[0],1-w[2]/feed(lam if param=='phi' else fixed)[0],re,im,*w])
        if lam<lam_lo or lam>lam_hi: break
        ds=min(ds*1.3,2e-3)
    return np.array(out)

def special_points(br):
    lam=br[:,0]; d=np.diff(lam)
    folds=np.where(np.sign(d[:-1])*np.sign(d[1:])<0)[0]+1
    re=br[:,3]
    sw=np.where(np.sign(re[:-1])*np.sign(re[1:])<0)[0]
    hopf=[i for i in sw if br[i,4]>1e-6 and br[i+1,4]>1e-6]       # complex pair crossing
    return folds,hopf

# =====================================================================
#                           RUN + PLOTS
# =====================================================================
import matplotlib.pyplot as plt

def draw(ax,br,xcol,ycol,color,label=None):
    st=br[:,3]<0
    x=br[:,xcol]; y=br[:,ycol]
    ax.plot(np.where(st,x,np.nan),np.where(st,y,np.nan),'-',color=color,lw=2,label=label)
    ax.plot(np.where(~st,x,np.nan),np.where(~st,y,np.nan),'--',color=color,lw=1.5)

def mark(ax,br,xcol,ycol):
    F,H=special_points(br)
    ax.plot(br[F,xcol],br[F,ycol],'ko',ms=6,zorder=5)
    ax.plot(br[H,xcol],br[H,ycol],'r^',ms=7,zorder=5)

# ---- (1) Tc S-curve at base phi ----
w_cold=start_state(240.0,phi0)
br_Tc=continuation('Tc',phi0,240.0,100.0,420.0,w_cold)
F,H=special_points(br_Tc)
print("S-curve in Tc (phi=%.2f, U=%g, tau=%g s):"%(phi0,U,tau))
for i in F: print("  fold  : Tc=%.2f K  T=%.1f K  X=%.3f"%(br_Tc[i,0],br_Tc[i,1],br_Tc[i,2]))
for i in H: print("  Hopf  : Tc=%.2f K  T=%.1f K  X=%.3f  period=%.2f h"%(br_Tc[i,0],br_Tc[i,1],br_Tc[i,2],2*np.pi/br_Tc[i,4]/3600))

# ---- (2) phi bifurcation diagrams at fixed Tc ----
Tc_list=[310.0,320.0,330.0]
cols=['tab:blue','tab:green','tab:orange']
br_phi={}
for Tc_,c in zip(Tc_list,cols):
    hot=start_state(360.0,phi0,hours=60)
    w_hot=start_state(Tc_,phi0,x0=list(hot))
    up=continuation('phi',Tc_,phi0,-0.2,1.0,w_hot,direction=-1,maxpts=4000)   # hot -> fold -> middle branch
    w_cld=start_state(Tc_,phi0)
    cd=continuation('phi',Tc_,phi0,0.0,1.0,w_cld,direction=-1,maxpts=4000)
    cu=continuation('phi',Tc_,phi0,0.0,1.0,w_cld,direction=+1,maxpts=4000)
    hu=continuation('phi',Tc_,phi0,0.0,1.0,w_hot,direction=+1,maxpts=4000)
    br_phi[Tc_]=[up,cd,cu,hu]
    F2,H2=special_points(up)
    print("Tc=%g K: "%Tc_+"  ".join("fold at phi=%.3f (X=%.3f)"%(up[i,0],up[i,2]) for i in F2)+"  "+"  ".join("Hopf at phi=%.3f"%up[i,0] for i in H2))

# ---- (3) two-parameter map: fold / Hopf loci in (phi, Tc) ----
phis=np.arange(0.40,1.001,0.05); ign=[];ext=[];hop=[]
for ph in phis:
    wc=start_state(240.0,ph)
    b=continuation('Tc',ph,240.0,100.0,420.0,wc)
    Fp,Hp=special_points(b)
    fo=sorted(b[Fp,0])
    ign.append((ph,fo[-1]) if len(fo)>=2 else (ph,np.nan))
    ext.append((ph,fo[0])  if len(fo)>=2 else (ph,np.nan))
    hop.append((ph,b[Hp[0],0]) if len(Hp)>0 else (ph,np.nan))
ign,ext,hop=map(np.array,(ign,ext,hop))

# ---- figure ----
fig,ax=plt.subplots(2,2,figsize=(13,9))
draw(ax[0,0],br_Tc,0,2,'tab:blue'); mark(ax[0,0],br_Tc,0,2)
ax[0,0].set_xlim(240,380); ax[0,0].set_xlabel(r"$T_c$ (K)"); ax[0,0].set_ylabel("Conversion of MMA"); ax[0,0].set_title("(a) S-curve: conversion vs jacket temperature")
draw(ax[0,1],br_Tc,0,1,'tab:red');  mark(ax[0,1],br_Tc,0,1)
ax[0,1].set_xlim(240,380); ax[0,1].set_xlabel(r"$T_c$ (K)"); ax[0,1].set_ylabel("Reactor T (K)"); ax[0,1].set_title("(b) S-curve: reactor temperature vs jacket temperature")
for Tc_,c in zip(Tc_list,cols):
    for k,b in enumerate(br_phi[Tc_]): draw(ax[1,0],b,0,2,c,label=(r"$T_c$=%g K"%Tc_ if k==0 else None))
    mark(ax[1,0],br_phi[Tc_][0],0,2)
ax[1,0].set_xlim(0.3,1.0); ax[1,0].set_xlabel(r"Feed monomer volume fraction $\phi_{M,in}$"); ax[1,0].set_ylabel("Conversion of MMA"); ax[1,0].legend(); ax[1,0].set_title("(c) Bifurcation diagram in feed volume fraction")
ax[1,1].plot(ign[:,0],ign[:,1],'ko-',label="ignition fold")
ax[1,1].plot(ext[:,0],ext[:,1],'bs-',label="extinction fold")
ax[1,1].plot(hop[:,0],hop[:,1],'r^--',label="Hopf")
ax[1,1].set_xlabel(r"Feed monomer volume fraction $\phi_{M,in}$"); ax[1,1].set_ylabel(r"$T_c$ (K)"); ax[1,1].legend(); ax[1,1].set_title("(d) Fold and Hopf loci (bistable region between folds)")
plt.tight_layout(); plt.savefig("bifurcation_diagrams.png",dpi=130); plt.show()
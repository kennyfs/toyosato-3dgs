"""Bundle adjustment of rigid frames (one 6-DoF correction per frame) on viewing rays; Schur complement, Cauchy weights, soft prior to the starting pose.
State of frame f: rotation Q_f and shift t_f applied to the training pose: centre = C_f + t_f + Q_f o, direction = Q_f r   (r, o = ray and lens offset in world axes of the training pose)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.transform import Rotation as Ro
FL=720.
def sk(v): z=np.zeros(len(v)); return np.stack([np.stack([z,-v[:,2],v[:,1]],1),np.stack([v[:,2],z,-v[:,0]],1),np.stack([-v[:,1],v[:,0],z],1)],1)
class BA:
    def __init__(s,C,fr,pt,r,o,fixed,prior_t=.5,prior_r=5.,smooth=(),sm_t=.02,sm_r=.2,loose=None,loose_t=.5,loose_r=10.,sm_w=None):
        # prior: weak pull of every correction to zero (fixes the gauge). smooth: pairs (f, g) of neighbouring key frames of one pass whose corrections should agree
        # within sm_t metres / sm_r degrees (keeps the within-pass shape of the original solution). loose: frames with a poor starting pose (weaker prior, no smoothness).
        s.C,s.fr,s.pt,s.r,s.o=C,fr,pt,r,o; s.F=len(C); s.Q=np.tile(np.eye(3),(s.F,1,1)); s.t=np.zeros((s.F,3)); s.free=~fixed
        s.pr=np.tile(np.r_[[1/np.radians(prior_r)**2]*3,[1/prior_t**2]*3],(s.F,1))
        if loose is not None: s.pr[loose]=np.r_[[1/np.radians(loose_r)**2]*3,[1/loose_t**2]*3]
        s.pr=s.pr.ravel(); s.sm=np.array(smooth,int).reshape(-1,2); s.SW=np.tile(np.r_[[1/np.radians(sm_r)**2]*3,[1/sm_t**2]*3],(len(s.sm),1))
        if sm_w is not None: s.SW=np.array(sm_w,float).reshape(-1,6)      # per link weights (1/sigma^2), e.g. near-rigid passes
    def rays(s,k=slice(None)): f=s.fr[k]; Q=s.Q[f]; return s.C[f]+s.t[f]+np.einsum("nij,nj->ni",Q,s.o[k]),np.einsum("nij,nj->ni",Q,s.r[k])
    def drop(s,keep):      # remove observations, re-index points, drop points left with fewer than 2 observations
        s.fr,s.pt,s.r,s.o=s.fr[keep],s.pt[keep],s.r[keep],s.o[keep]; u,inv,c=np.unique(s.pt,return_inverse=True,return_counts=True); k=c[inv]>=2
        s.fr,s.r,s.o=s.fr[k],s.r[k],s.o[k]; s.pt=np.unique(inv[k],return_inverse=True)[1]
    def tri(s,it=12,sc=20.):      # robust midpoint of all rays of each point
        c,d=s.rays(); n=s.pt.max()+1; w=np.ones(len(c)); X=None
        for i in range(it):
            A=(np.eye(3)[None]-d[:,:,None]*d[:,None,:])*w[:,None,None]; b=np.einsum("nij,nj->ni",A,c); H=np.zeros((n,3,3)); g=np.zeros((n,3)); np.add.at(H,s.pt,A); np.add.at(g,s.pt,b); H+=np.eye(3)*1e-9; X=np.linalg.solve(H,g[...,None])[...,0]
            v=X[s.pt]-c; z=np.linalg.norm(v,axis=1); e=np.linalg.norm(np.cross(d,v),axis=1)/np.maximum(z,1e-6)*FL; w=1/np.maximum(z,.3)**2/(1+(e/sc)**2)
        s.X=X; return s.err()
    def err(s):
        c,d=s.rays(); v=s.X[s.pt]-c; z=np.linalg.norm(v,axis=1); u=v/np.maximum(z,1e-9)[:,None]; e=np.linalg.norm(np.cross(d,u),axis=1)*FL; return np.where((u*d).sum(1)>0,e,1e3)
    def step(s,sc,lam):
        c,d=s.rays(); f=s.fr; v=s.X[s.pt]-c; z=np.maximum(np.linalg.norm(v,axis=1),1e-6); u=v/z[:,None]
        a=np.where(np.abs(d[:,:1])<.7,np.array([[1.,0,0]]),np.array([[0,1.,0]])); e1=np.cross(d,a); e1/=np.linalg.norm(e1,axis=1)[:,None]; e2=np.cross(d,e1); B=np.stack([e1,e2],1)      # residual = B(d) u, 2 numbers
        res=np.einsum("nij,nj->ni",B,u)*FL; e=np.linalg.norm(res,axis=1); w=1/(1+(e/sc)**2); w=np.where((u*d).sum(1)>0,w,0)
        Pj=(np.eye(3)[None]-u[:,:,None]*u[:,None,:])/z[:,None,None]; JX=np.einsum("nij,njk->nik",B,Pj)*FL; Qo=c-s.C[f]-s.t[f]
        Jt=-JX; Jr=np.einsum("nij,njk->nik",B,sk(u))*FL+np.einsum("nij,njk->nik",JX,sk(Qo))      # turning the frame by w: d -> d + w x d, centre offset -> + w x Qo; seen from the ray's own frame u turns by -w
        J=np.concatenate([Jr,Jt],2); nP=len(s.X); F6=6*s.F; n=len(f); row=np.repeat(np.arange(2*n),6); sw=np.sqrt(w)[:,None,None]
        Jc=sp.csr_matrix(((J*sw).ravel(),(row,(f[:,None,None]*6+np.arange(6)[None,None]).repeat(2,1).ravel())),(2*n,F6)); Jp=sp.csr_matrix(((JX*sw).ravel(),(np.repeat(np.arange(2*n),3),(s.pt[:,None,None]*3+np.arange(3)[None,None]).repeat(2,1).ravel())),(2*n,3*nP)); rw=(res*sw[:,0]).ravel()
        V=np.zeros((nP,3,3)); np.add.at(V,s.pt,np.einsum("nji,njk,n->nik",JX,JX,w)); tr=np.trace(V,axis1=1,axis2=2); V+=np.eye(3)*(lam*tr/3+1e-6)[:,None,None]; Vi=np.linalg.inv(V); VI=sp.bsr_matrix((Vi,np.arange(nP),np.arange(nP+1)),(3*nP,3*nP)).tocsr()
        W=(Jc.T@Jp).tocsr(); gc=-(Jc.T@rw); gp=-(Jp.T@rw); U=(Jc.T@Jc).toarray(); xs=np.c_[Ro.from_matrix(s.Q).as_rotvec(),s.t]; gc-=s.pr*xs.ravel()
        for (f,g),sw in zip(s.sm,s.SW):
            d=(xs[f]-xs[g])*sw; gc[6*f:6*f+6]-=d; gc[6*g:6*g+6]+=d; i,j=np.arange(6*f,6*f+6),np.arange(6*g,6*g+6); U[i,i]+=sw; U[j,j]+=sw; U[i,j]-=sw; U[j,i]-=sw
        U[np.arange(F6),np.arange(F6)]*=1+lam; U[np.arange(F6),np.arange(F6)]+=s.pr+1e-6
        T=W@VI; A=U-(T@W.T).toarray(); g=gc-T@gp; m=np.repeat(s.free,6); x=np.zeros(F6); x[m]=cho_solve(cho_factor(A[np.ix_(m,m)],overwrite_a=True,check_finite=False),g[m]); y=VI@(gp-W.T@x); return x.reshape(-1,6),y.reshape(-1,3)
    def cost(s,sc):      # same units as the step: px^2 for the data (Cauchy), squared normalised residuals for prior and smoothness
        e=np.minimum(s.err(),1e3); xs=np.c_[Ro.from_matrix(s.Q).as_rotvec(),s.t]; c=sc**2*np.log1p((e/sc)**2).sum()+(s.pr*xs.ravel()**2).sum()
        if len(s.sm): c+=(((xs[s.sm[:,0]]-xs[s.sm[:,1]])**2)*s.SW).sum()
        return c
    def solve(s,sc,it=8,verbose=True):
        lam=1e-3; c0=s.cost(sc)
        for i in range(it):
            x,y=s.step(sc,lam); Q,t,X=s.Q.copy(),s.t.copy(),s.X.copy(); s.Q=Ro.from_rotvec(x[:,:3]).as_matrix()@s.Q; s.t=s.t+x[:,3:]; s.X=s.X+y; c=s.cost(sc)
            if c<c0: done=(c0-c)<1e-5*c0; c0=c; lam=max(lam/5,1e-7)
            else: s.Q,s.t,s.X=Q,t,X; lam*=10; done=lam>10
            if done: break
        if verbose: e=s.err(); print("   scale %.1f px, %d steps: median error %.2f px, within 3 px %.1f %%"%(sc,i+1,np.median(e),100*(e<3).mean()),flush=True)
if __name__=="__main__":      # check on made-up data: two passes through the same corridor, the second one starts 15 cm and 0.5 degrees off and drifts
    rng=np.random.default_rng(0); n=60; C=np.r_[np.c_[np.linspace(0,20,n),rng.normal(0,.05,(n,2))],np.c_[np.linspace(20,0,n),.5+rng.normal(0,.05,(n,2))]]; X=np.c_[rng.uniform(-3,23,6000),rng.choice([-2.,2.5],6000)+rng.normal(0,.05,6000),rng.uniform(-1.5,1.5,6000)]
    rng=np.random.default_rng(1); fr=[];pid=[]
    for f in range(2*n): d=np.linalg.norm(X-C[f],axis=1); k=rng.choice(np.where(d<4)[0],120,replace=False); fr+=[f]*len(k); pid+=list(k)
    fr=np.array(fr); u,pt=np.unique(pid,return_inverse=True); cnt=np.bincount(pt); keep=cnt[pt]>=2; fr=fr[keep]; pid=np.array(pid)[keep]; u,pt=np.unique(pid,return_inverse=True); o=rng.normal(0,.01,(len(fr),3)); v=X[pid]-C[fr]-o; r=v/np.linalg.norm(v,axis=1)[:,None]+rng.normal(0,.7/FL,(len(fr),3)); r/=np.linalg.norm(r,axis=1)[:,None]; bad=rng.random(len(fr))<.08; r[bad]=np.roll(r[bad],1,0)
    true_t=np.zeros((2*n,3)); true_r=np.zeros((2*n,3)); s=np.linspace(1,.3,n)[:,None]; true_t[n:]=s*[.1,-.11,.03]; true_r[n:]=s*np.radians([.1,.1,.5]); Q=Ro.from_rotvec(true_r).as_matrix()      # training pose = true pose moved by the inverse
    Ct=C-true_t; rt=np.einsum("nji,nj->ni",Q[fr],r); ot=np.einsum("nji,nj->ni",Q[fr],o); b=BA(Ct,fr,pt,rt,ot,np.zeros(2*n,bool),prior_t=.3,prior_r=3.,smooth=[(i,i+1) for i in range(2*n-1) if i!=n-1]); e=b.tri(); print("start: median %.2f px"%np.median(e))
    for sc in (30,10,4,2): b.tri(8,sc) if sc>10 else None; b.solve(sc)
    D=b.t-true_t; g=D.mean(0); print("common shift (gauge) cm",(g*100).round(2)); d=np.linalg.norm(D-g,axis=1)*100; print("left-over position error: first pass median %.2f cm, second pass median %.2f cm, max %.2f cm (start: %.1f cm)"%(np.median(d[:n]),np.median(d[n:]),d.max(),np.linalg.norm(true_t,axis=1).max()*100))

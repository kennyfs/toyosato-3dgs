"""which point of the rig is right in the exterior poses? For ONE lens alone: photo pairs whose heading differs a lot (turns, side views), camera centre = lens 0 centre + s * rig axis (rotation unchanged); the s with the smallest epipolar error is where that lens really is relative to the training trajectory. pivot.py PART CLIPS NPROC N"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys; src=open(sys.path[0]+"/lens_gap.py").read().split('if __name__=="__main__":')[0]; exec(src); N=int(sys.argv[4]); S=np.linspace(-.25,.4,66); Ki=np.linalg.inv(K)
def ep(w):
    a,b,va,vb=w; A,B=feat(va,a),feat(vb,b)
    if A is None or B is None: return None
    m=match(A,B,.72)
    if len(m)<25: return None
    x=A[0][list(m)]; y=B[0][list(m.values())]
    if len(np.unique(y.round(),axis=0))<.8*len(y): return None
    _,I=cv2.findEssentialMat(x,y,K,cv2.USAC_MAGSAC,.9999,1.0)
    if I is None or I.sum()<25: return None
    I=I.ravel()>0; x=np.c_[x[I],np.ones(I.sum())]; y=np.c_[y[I],np.ones(I.sum())]; o=[]
    for s in S:
        M=[]
        for v,k in ((va,a),(vb,b)): Q=F[k][v].copy(); Q[:3,3]=F[k]["L0C"][:3,3]+s*axis(k); M.append(Q)
        E=np.linalg.inv(M[1])@M[0]; R_,t=E[:3,:3],E[:3,3]; tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]); l=x@(Ki.T@tx@R_@Ki).T; o.append(np.median(np.abs((l*y).sum(1))/np.maximum(np.hypot(l[:,0],l[:,1]),1e-9)))
    return int(va[1]),o,a,b
W=[]; ax={k:axis(k) for k in ks}; C=np.array([F[k]["L0C"][:3,3] for k in ks]); AX=np.array([ax[k] for k in ks]); rng=np.random.default_rng(1)
for i,a in enumerate(ks):
    d=np.linalg.norm(C-C[i],axis=1); h=np.degrees(np.arccos(np.clip(AX@AX[i],-1,1))); js=[j for j in np.flatnonzero((d>.3)&(d<4)&(h>35)) if j>i]
    for j in rng.permutation(js)[:3]:
        for l in "01":
            c=[(F[a]["L"+l+p][:3,2]@F[ks[j]]["L"+l+q][:3,2],"L"+l+p,"L"+l+q) for p in "CLR" for q in "CLR" if "L"+l+p in F[a] and "L"+l+q in F[ks[j]]]
            if c and max(c)[0]>.9: W.append((a,ks[j],max(c)[1],max(c)[2]))
n=len(W); W=[W[i] for i in rng.permutation(n)[:N]]; need=sorted({(v,k) for a,b,p,q in W for v,k in ((p,a),(q,b))})
with mp.get_context("fork").Pool(np_) as p: MEM.update(p.imap_unordered(fe,need,chunksize=2))
with mp.get_context("fork").Pool(np_) as p: R=[r for r in p.imap_unordered(ep,W,chunksize=4) if r]
print(f"{part} {clips}: {len(W)} of {n} turned pairs, {len(R)} matched, training gap {100*gap0:.1f} cm")
for l in (0,1):
    E=np.array([r[1] for r in R if r[0]==l])
    if len(E)<8: print("  lens",l,"only",len(E)); continue
    q=np.mean(np.minimum(E,20),0); B=[S[np.mean(np.minimum(E[rng.integers(0,len(E),len(E))],20),0).argmin()] for _ in range(300)]; at=lambda g:np.median(E[:,np.argmin(np.abs(S-g))]); print(f"  lens {l}: {len(E)} pairs | best place {100*S[q.argmin()]:+.0f} cm along the axis from the training position of lens 0 (90 % range {100*np.percentile(B,5):+.0f}..{100*np.percentile(B,95):+.0f}) | median error px at 0: {at(0):.2f}, at 2 cm {at(.02):.2f}, at the training gap {at(gap0):.2f}, best {np.median(E[:,q.argmin()]):.2f}")

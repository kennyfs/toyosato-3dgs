"""real distance between the two lens centres in the training poses' units. Points: SIFT matches between two photos of ONE lens (frames a, b, walked >= .35 m), triangulated with the training poses; then matched to a photo of the OTHER lens (frame c, near in time) and reprojected with lens gap g (c's pose moved along the rig z axis only). Error against g -> best g. lens_gap.py PART CLIPS NPROC"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,json,collections,numpy as np,cv2,multiprocessing as mp
cv2.setNumThreads(1); sys.path.insert(0,REPO); from toyo.views import ViewRig; vr=ViewRig()
X=D3+"/xfer/toyosato/"; T=D3+"/toyosato/"; part,clips,np_=sys.argv[1],sys.argv[2].split(","),int(sys.argv[3])
JS,IM,PE={**({"FILE":(os.environ["TRANSFORMS"],os.environ["IMAGES"],os.environ.get("PEOPLE","none/"))} if part=="FILE" else {}),"T":("inT/transforms_T.json",T+"inA/stage/images/",T+"inTb/people/"),"E":("inEb/transforms_Eb.json",T+"inEa/images/",T+"inEd/people/"),"L":("inLb/transforms_Lb.json",T+"inLa/images/",T+"inLc/people/")}[part]
F=collections.defaultdict(dict)
for f in json.load(open(X+JS))["frames"]: v,k=f["file_path"][:-4].split("/")[-2:]; F[k][v]=np.array(f["transform_matrix"])@np.diag([1,-1,-1,1.])
F={k:d for k,d in F.items() if "L0C" in d and "L1C" in d and k[:3] in clips}; ks=sorted(F); gap0=np.median([np.linalg.norm(F[k]["L1C"][:3,3]-F[k]["L0C"][:3,3]) for k in ks]); zs={k:(F[k]["L1C"][:3,3]-F[k]["L0C"][:3,3]) for k in ks}; Zr=vr.C["L1C"]/np.linalg.norm(vr.C["L1C"])
def axis(k): v="L0C"; R=F[k][v][:3,:3]@vr.R_rv[v].T; return R@Zr      # unit vector lens 0 -> lens 1 in the world
K=np.array([[720,0,720],[0,720,720],[0,0,1.]]); G=np.linspace(-.05,.25,61)
MEM={}
def feat(v,k):
    if (v,k) in MEM: return MEM[(v,k)]
    im=cv2.imread(IM+f"{v}/{k}.jpg",0); m=cv2.imread(PE+f"{v}/{k}.png",0); r=None
    if im is not None: q,d=cv2.SIFT_create(3000,contrastThreshold=.02).detectAndCompute(im,None if m is None else (m==0).astype(np.uint8)*255); r=(np.array([x.pt for x in q]),d) if len(q)>50 else None
    return r
def match(A,B,t=.75): return {x.queryIdx:x.trainIdx for x,y in cv2.BFMatcher().knnMatch(A[1],B[1],k=2) if x.distance<t*y.distance}
SIDE=[(a,b) for a in ("L1L","L1R") for b in ("L0L","L0R") if vr.R_rv[a][:,2]@vr.R_rv[b][:,2]>.2]+[("L1U","L0U")]
def one(w):
    a,b,c,(v1,v0),flip=w; va,vc=(v0,v1) if flip else (v1,v0)          # flip: points from lens 0, tested in lens 1
    if va not in F[a] or va not in F[b] or vc not in F[c]: return []
    A,B,C=feat(va,a),feat(va,b),feat(vc,c)
    if None in (A,B,C): return []
    m1,m2=match(A,B),match(A,C,.8); i=[q for q in m1 if q in m2]
    if len(i)<6: return []
    x,y,z=A[0][i],B[0][[m1[q] for q in i]],C[0][[m2[q] for q in i]]; Wa,Wb,Wc=[np.linalg.inv(F[k][v]) for k,v in ((a,va),(b,va),(c,vc))]
    P=cv2.triangulatePoints(K@Wa[:3],K@Wb[:3],x.T,y.T); P=(P[:3]/P[3]).T
    def pr(W,Q): q=Q@W[:3,:3].T+W[:3,3]; return np.where(q[:,2:]>.2,q[:,:2]/np.maximum(q[:,2:],.2)*720+720,1e6)
    ra=P-F[a][va][:3,3]; rb=P-F[b][va][:3,3]; par=np.degrees(np.arccos(np.clip((ra*rb).sum(1)/np.linalg.norm(ra,axis=1)/np.linalg.norm(rb,axis=1),-1,1))); d=np.linalg.norm(P-F[c][vc][:3,3],axis=1); ok=(np.abs(pr(Wa,P)-x).max(1)<2)&(np.abs(pr(Wb,P)-y).max(1)<2)&(par>4)&(d<20)
    if ok.sum()<4: return []
    P,z,d=P[ok],z[ok],d[ok]; ax=axis(c); E=[]
    for g in G:      # c's camera at gap g instead of gap0: lens 1 = lens 0 + g*axis
        s=(gap0-g)*(1 if flip else -1); M=F[c][vc].copy(); M[:3,3]+= -s*ax if flip else -s*ax; 
        # not flipped: the points come from lens 1 (placed at gap0 from lens 0); the true lens 0 is then at lens1 - g*axis = lens0 + (gap0-g)*axis
        M[:3,3]=F[c][vc][:3,3]+((gap0-g)*ax if not flip else (g-gap0)*ax); E.append(np.linalg.norm(pr(np.linalg.inv(M),P)-z,axis=1))
    E=np.array(E); k=E.min(0)<12; return [(e.tolist(),float(q),c[:3],flip) for e,q in zip(E.T[k],d[k])]
def fe(w): return w,feat(*w)
if __name__=="__main__":
    fps=lambda s:25. if s in("087","088") else 29.97; W=[]; rng=np.random.default_rng(0)
    AN=set(np.linspace(5,len(ks)-50,int(sys.argv[4])).astype(int).tolist())
    for i,a in enumerate(ks):
        if i not in AN: continue
        for b in ks[i+1:i+30]:
            if b[:3]!=a[:3]: break
            if .3<np.linalg.norm(F[a]["L0C"][:3,3]-F[b]["L0C"][:3,3])<.8 and int(b[4:])-int(a[4:])<60:
                for c in [q for q in ks[max(0,i-25):i+45] if q[:3]==a[:3] and abs(int(q[4:])-int(a[4:]))<75 and np.linalg.norm(F[q]["L0C"][:3,3]-F[a]["L0C"][:3,3])>.3][::9][:4]:
                    W+=[(a,b,c,s,fl) for s in SIDE for fl in (0,1)]
                break
    n=len(W); need=sorted({(v,k) for a,b,c,(v1,v0),fl in W for v,k in (((v0,a),(v0,b),(v1,c)) if fl else ((v1,a),(v1,b),(v0,c)))})
    with mp.get_context("fork").Pool(np_) as p: MEM.update(p.imap_unordered(fe,need,chunksize=2))
    print(len(need),"photos",flush=True)
    with mp.get_context("fork").Pool(np_) as p: R=[x for r in p.imap_unordered(one,W,chunksize=6) for x in r]
    print(f"{part} {clips}: training gap {100*gap0:.1f} cm; {len(W)} of {n} triplets, {len(R)} points seen by both lenses, distance p50 {np.median([r[1] for r in R]) if R else 0:.1f} m")
    if len(R)>30:
        E=np.array([r[0] for r in R]); fl=np.array([r[3] for r in R]); rob=lambda e:np.mean(np.minimum(e,15),0)
        for nm,k in (("all",fl>=0),("points from lens 1, seen by lens 0",fl==0),("points from lens 0, seen by lens 1",fl==1)):
            if k.sum()>20:
                q=rob(E[k]); i=[np.argmin(np.abs(G-g)) for g in (gap0,.0205)]; md=lambda j:np.median(E[k][:,j]); B=[G[rob(E[k][rng.integers(0,k.sum(),k.sum())]).argmin()] for _ in range(100)]; print(f"   {nm}: {k.sum()} pts | best gap {100*G[q.argmin()]:.1f} cm (bootstrap {100*np.percentile(B,5):.1f}..{100*np.percentile(B,95):.1f}) | median error px: training gap {md(i[0]):.2f}, 2.05 cm {md(i[1]):.2f}, best {md(q.argmin()):.2f}")

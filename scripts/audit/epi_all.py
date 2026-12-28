"""distance (px, 1440 photos, f 720) of SIFT matches to the epipolar line given by the TRAINING poses. near = next frame of the same clip >= .25 m away; cross = another pass (> 20 s apart or another clip), < 1.2 m away, same viewing direction. epi_all.py PART STEP -> epi_PART.json"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,json,collections,numpy as np,cv2,multiprocessing as mp
cv2.setNumThreads(1); X=D3+"/xfer/toyosato/"; T=D3+"/toyosato/"; part,step=sys.argv[1],int(sys.argv[2])
JS,IM={"T":("inT/transforms_T.json",T+"inA/stage/images/"),"E":("inEb/transforms_Eb.json",T+"inEa/images/"),"L":("inLb/transforms_Lb.json",T+"inLa/images/")}[part]; PE={"T":T+"inTb/people/","E":T+"inEd/people/","L":T+"inLc/people/"}[part]
P={}
for f in json.load(open(X+JS))["frames"]: p=f["file_path"].split("/"); P[(p[-2],p[-1][:-4])]=np.array(f["transform_matrix"])@np.diag([1,-1,-1,1.])
K=np.array([[720,0,720],[0,720,720],[0,0,1.]]); Ki=np.linalg.inv(K)
def feat(a):
    im=cv2.imread(IM+f"{a[0]}/{a[1]}.jpg",0)
    if im is None: return None
    m=cv2.imread(PE+f"{a[0]}/{a[1]}.png",0); m=(m==0).astype(np.uint8)*255 if m is not None else None; k,d=cv2.SIFT_create(2500).detectAndCompute(im,m); return (np.array([q.pt for q in k]),d) if len(k)>50 else None
def pair(a):
    kind,p,q=a; A,B=feat(p),feat(q)
    if A is None or B is None: return None
    m=cv2.BFMatcher().knnMatch(A[1],B[1],k=2); m=[x for x,y in m if x.distance<.72*y.distance]
    if len(m)<40: return None
    x=np.c_[A[0][[i.queryIdx for i in m]],np.ones(len(m))]; y=np.c_[B[0][[i.trainIdx for i in m]],np.ones(len(m))]; E=np.linalg.inv(P[q])@P[p]; R,t=E[:3,:3],E[:3,3]; tx=np.array([[0,-t[2],t[1]],[t[2],0,-t[0]],[-t[1],t[0],0]]); F=Ki.T@tx@R@Ki
    _,I=cv2.findEssentialMat(x[:,:2],y[:,:2],K,cv2.USAC_MAGSAC,.9999,1.0); 
    if I is None or I.sum()<30: return None
    I=I.ravel()>0; l=x[I]@F.T; e=np.abs((l*y[I]).sum(1))/np.maximum(np.hypot(l[:,0],l[:,1]),1e-9); return kind,"/".join(p),"/".join(q),round(float(np.linalg.norm(t)),2),int(I.sum()),round(float(np.median(e)),2),round(float(np.percentile(e,90)),2)
if __name__=="__main__":
    fps=lambda s:25. if s in("087","088") else 29.97; G=collections.defaultdict(list); W=[]
    for v,k in P: G[(v,k[:3])].append(k)
    for v in ("L1C","L0L"):
        ks=sorted(k for w,k in P if w==v); C=np.array([P[(v,k)][:3,3] for k in ks]); Z=np.array([P[(v,k)][:3,2] for k in ks]); sec=np.array([int(k[4:])/fps(k[:3]) for k in ks]); seg=np.array([k[:3] for k in ks])
        for i in range(0,len(ks),step):
            d=np.linalg.norm(C-C[i],axis=1); s=(seg==seg[i]); n=np.flatnonzero(s&(sec>sec[i])&(d>=.25)&(d<1.5)&(sec-sec[i]<4))
            if len(n): W.append(("near",(v,ks[i]),(v,ks[n[0]])))
            c=np.flatnonzero((d<1.2)&(d>.15)&(Z@Z[i]>.88)&(~s|(np.abs(sec-sec[i])>20)))
            if len(c): W.append(("cross",(v,ks[i]),(v,ks[c[np.argmin(d[c])]])))
    with mp.get_context("fork").Pool(int(sys.argv[3])) as p: R=[r for r in p.imap_unordered(pair,W,chunksize=4) if r]
    json.dump(R,open(sys.path[0]+f"/epi_{part}.json","w"))
    for k in ("near","cross"):
        a=np.array([r[5] for r in R if r[0]==k]); 
        if len(a): print(f"{part} {k}: {len(a)} of {sum(w[0]==k for w in W)} pairs | median error px p50 {np.median(a):.2f} p90 {np.percentile(a,90):.2f} p99 {np.percentile(a,99):.2f} | share > 2 px {np.mean(a>2):.3f}, > 4 px {np.mean(a>4):.3f}")
    print("worst:",[(r[0],r[1],r[2],r[3],r[4],r[5]) for r in sorted(R,key=lambda r:-r[5])[:10]])

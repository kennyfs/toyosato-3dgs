"""every pair of different passes (epi_all.py's test, no sampling), by clip pair and place; also the pose needed: E from the matches against the training pose (rotation difference, direction of the baseline)"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,json,collections,numpy as np,cv2; sys.argv=[sys.argv[0],sys.argv[1],"1",sys.argv[2]]; src=open(sys.path[0]+"/epi_all.py").read().split('if __name__=="__main__":')[0]; exec(src)
def rd(a):
    kind,p,q=a; r=pair(a)
    if r is None: return None
    A,B=feat(p),feat(q); m=cv2.BFMatcher().knnMatch(A[1],B[1],k=2); m=[x for x,y in m if x.distance<.72*y.distance]; x=A[0][[i.queryIdx for i in m]]; y=B[0][[i.trainIdx for i in m]]; E,I=cv2.findEssentialMat(x,y,K,cv2.USAC_MAGSAC,.9999,1.0); _,R,t,_=cv2.recoverPose(E,x,y,K,mask=I.copy()); M=np.linalg.inv(P[q])@P[p]; dR=np.degrees(np.arccos(np.clip((np.trace(R@M[:3,:3].T)-1)/2,-1,1))); dt=np.degrees(np.arccos(np.clip(t[:,0]@M[:3,3]/np.linalg.norm(M[:3,3]),-1,1))); return r+(round(float(dR),2),round(float(dt),1))
fps=lambda s:25. if s in("087","088") else 29.97; W=[]
for v in ("L1C","L0L","L1L","L0R"):
    ks=sorted(k for w,k in P if w==v); C=np.array([P[(v,k)][:3,3] for k in ks]); Z=np.array([P[(v,k)][:3,2] for k in ks]); sec=np.array([int(k[4:])/fps(k[:3]) for k in ks]); seg=np.array([k[:3] for k in ks])
    for i in range(len(ks)):
        d=np.linalg.norm(C-C[i],axis=1); s=seg==seg[i]; c=np.flatnonzero((d<1.2)&(d>.15)&(Z@Z[i]>.88)&(~s|(np.abs(sec-sec[i])>20))&(np.arange(len(ks))>i))
        if len(c): W.append(("cross",(v,ks[i]),(v,ks[c[np.argmin(d[c])]])))
n=len(W); W=[W[i] for i in np.unique(np.linspace(0,n-1,min(n,int(sys.argv[3])*45)).astype(int))]
with mp.get_context("fork").Pool(int(sys.argv[3])) as p: R=[r for r in p.imap_unordered(rd,W,chunksize=2) if r]
json.dump(R,open(sys.path[0]+f"/cross_{part}.json","w")); a=np.array([r[5] for r in R]); print(f"{part}: {n} candidate pairs, {len(W)} tried, {len(R)} matched | px p50 {np.median(a):.2f} p90 {np.percentile(a,90):.2f} | > 2 px {np.mean(a>2):.3f} > 4 px {np.mean(a>4):.3f}")
G=collections.defaultdict(list)
for r in R: k1,k2=r[1].split("/")[1],r[2].split("/")[1]; G[(k1[:3],int(k1[4:])//200*200,k2[:3],int(k2[4:])//200*200)].append((r[5],r[7],r[8]))
for k,v in sorted(G.items(),key=lambda x:-np.median([y[0] for y in x[1]]))[:14]: v=np.array(v); print(f"  {k[0]} {k[1]}+ against {k[2]} {k[3]}+: {len(v)} pairs, median {np.median(v[:,0]):.2f} px, turned {np.median(v[:,1]):.2f} deg")

"""photo against render: median ratio per channel (linearised sRGB), per photo; spread along the route = colour drift that the per-photo correction hid during training"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import glob,numpy as np,cv2,multiprocessing as mp
cv2.setNumThreads(1); X=D3+"/xfer/toyosato/"; D=np.arange(256)/255.; D=np.where(D<=.04045,D/12.92,((D+.055)/1.055)**2.4)
def f(p):
    c=cv2.imread(p); g,r=c[:,:1440],c[:,1440:]; g=cv2.blur(g,(15,15)); r=cv2.blur(r,(15,15)); m=(g.min(2)>25)&(g.max(2)<235)&(r.min(2)>12)&(r.max(2)<245)
    if m.sum()<50000: return None
    q=np.log2(D[r[m]]/D[g[m]]); o=[np.median(q[:,::-1],0)]; 
    B=[]                                  # local: 6x6 blocks, green against the photo's own median
    L=np.full(m.shape,np.nan); L[m]=q[:,1]
    for y in range(6):
        for x in range(6):
            b=L[y*240:(y+1)*240,x*240:(x+1)*240]
            if np.isfinite(b).mean()>.4: B.append(np.nanmedian(b))
    return np.concatenate([o[0],[np.std(B) if len(B)>5 else np.nan]])
for s in ("inT_out/T","inS_out/S","inEa_out/Ea","inEb_out/Eb","inLa_out/La","inLb_out/Lb"):
    F=sorted(glob.glob(X+s+"/cmp_test/*.jpg"))
    with mp.get_context("fork").Pool(6) as P: R=np.array([x for x in P.map(f,F) if x is not None])
    if len(R)<3: print(s,len(R)); continue
    e=R[:,:3].mean(1); print(s,len(R),"photos | exposure offset stop: median %.2f, sd %.2f, p5 %.2f p95 %.2f"%(np.median(e),e.std(),*np.percentile(e,[5,95])),"| R-G: med %.2f sd %.2f"%(np.median(R[:,0]-R[:,1]),(R[:,0]-R[:,1]).std()),"| B-G: med %.2f sd %.2f"%(np.median(R[:,2]-R[:,1]),(R[:,2]-R[:,1]).std()),"| inside a photo sd %.2f"%np.nanmedian(R[:,3]))

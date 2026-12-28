"""shift between photo and render (cmp_test, cmp_trainview: photo | render): sub-pixel phase correlation of 128 px windows with texture, per photo: median vector, spread, RS-like part (shift against image row / column)"""
import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,glob,os,json,numpy as np,cv2,multiprocessing as mp
cv2.setNumThreads(1); X=D3+"/xfer/toyosato/"; W=128; H=cv2.createHanningWindow((W,W),cv2.CV_32F)
def f(p):
    c=cv2.imread(p,0).astype(np.float32); g,r=c[:,:1440],c[:,1440:]; bg=cv2.GaussianBlur(g,(0,0),1.2); br=cv2.GaussianBlur(r,(0,0),1.2); o=[]
    for y in range(0,1440-W+1,64):
        for x in range(0,1440-W+1,64):
            a,b=bg[y:y+W,x:x+W],br[y:y+W,x:x+W]
            if a.std()<12 or b.std()<8 or (r[y:y+W,x:x+W]<3).mean()>.02 or (g[y:y+W,x:x+W]<3).mean()>.02: continue
            gx=cv2.Sobel(a,cv2.CV_32F,1,0); gy=cv2.Sobel(a,cv2.CV_32F,0,1); e=np.linalg.eigvalsh(np.array([[np.mean(gx*gx),np.mean(gx*gy)],[np.mean(gx*gy),np.mean(gy*gy)]]))
            if e[0]<60: continue
            (dx,dy),q=cv2.phaseCorrelate((a-a.mean())/a.std(),(b-b.mean())/b.std(),H)
            if q>.25 and abs(dx)<20 and abs(dy)<20: o.append((x+W/2,y+W/2,dx,dy,q))
    return p,o
if __name__=="__main__":
    for s in sys.argv[1:]:
        for kind in ("cmp_test","cmp_trainview"):
            F=sorted(glob.glob(X+s+f"/{kind}/*.jpg"))
            with mp.get_context("fork").Pool(8) as P: R=[(p,np.array(o)) for p,o in P.map(f,F) if len(o)>=12]
            if not R: print(s,kind,"nothing"); continue
            med=np.array([np.median(o[:,2:4],0) for _,o in R]); mag=np.hypot(*med.T); al=np.concatenate([np.hypot(o[:,2],o[:,3]) for _,o in R]); res=np.concatenate([np.hypot(*(o[:,2:4]-np.median(o[:,2:4],0)).T) for _,o in R])
            print(f"{s} {kind}: {len(R)}/{len(F)} photos, {len(al)} windows | window shift px p50 {np.median(al):.2f} p90 {np.percentile(al,90):.2f} | per-photo median shift p50 {np.median(mag):.2f} p90 {np.percentile(mag,90):.2f} max {mag.max():.2f} | after removing it p50 {np.median(res):.2f} p90 {np.percentile(res,90):.2f} | mean vector {med.mean(0).round(2)}")

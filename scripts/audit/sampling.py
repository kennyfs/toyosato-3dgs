import os; D3=os.environ["DATA3D"]; REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sys,numpy as np,cv2,glob; sys.path.insert(0,REPO)
from toyo.views import ViewRig
import av,os
vr=ViewRig()
for v in ("L1C","L1L"):
    mx,my=vr.maps[v]; J=np.stack([np.gradient(mx,axis=1),np.gradient(my,axis=1),np.gradient(mx,axis=0),np.gradient(my,axis=0)],-1).reshape(1440,1440,2,2); s=np.linalg.svd(J[::40,::40].reshape(-1,2,2),compute_uv=False).reshape(36,36,2); ok=vr.valid[v][::40,::40]
    print(v,"fisheye px per photo px: centre %.2f"%s[18,18].max(),"| share of the photo where the video has more detail than the photo keeps (>1.05): %.2f"%(s[...,0][ok]>1.05).mean(),"| edge/corner",s[18,1].round(2),s[2,2].round(2))
D=D3+"/toyosato/s080/raw/insta360_videos/"
def spec(im):
    im=im.astype(np.float32); im-=im.mean(); w=np.hanning(im.shape[0]); F=np.abs(np.fft.fftshift(np.fft.fft2(im*w[:,None]*w[None])))**2; n=im.shape[0]; y,x=np.indices(F.shape)-n//2; r=np.hypot(x,y)/n; return np.array([F[(r>=a)&(r<a+.025)].mean() for a in np.arange(0,.5,.025)])
S=[]; 
for seg,ts in (("080",(20,60,90,130)),("081",(20,50)),("083",(20,50))):
    V=[f for f in os.listdir(D) if f"_10_{seg}" in f][0]; c=av.open(D+V); s=c.streams.video[0]; s.codec_context.thread_count=2
    for t in ts:
        c.seek(int(t/s.time_base),stream=s); g=[]
        for i,fr in enumerate(c.decode(s)):
            g.append(fr.to_ndarray(format="gray"))
            if i>=6: break
        g=max(g,key=lambda a:cv2.Laplacian(a[1000:1900,1000:1900],cv2.CV_32F).var()); S.append(spec(g[1440-512:1440+512,1440-512:1440+512]))
S=np.array(S); m=S.mean(0); f=np.arange(0,.5,.025)+.0125; nyq=.5/1.18
print("centre of the fisheye, power by frequency (cycles/px), noise floor = highest band:"); print(" ".join(f"{a:.2f}:{b/m[-1]:.1f}" for a,b in zip(f,m)))

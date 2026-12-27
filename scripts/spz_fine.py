"""Rewrite the colour part of an SPZ (made by Spark from PLY) with finer spherical harmonics: the usual writers keep 5 bits (degree 1) and 4 bits (degrees 2, 3) of the 8 the format
holds, and rounding makes neighbouring splats of a plain wall wrong in the same direction: coloured blotches, visible once the viewer brightens the picture x2.
Here: up to 8 bits and rounding with a random offset, so the errors of overlapping splats average out. Usage: spz_fine.py IN.ply IN.spz OUT.spz [bits1=8] [bits23=6]"""
import gzip, struct, sys, zlib, numpy as np
def ply(p):
    f=open(p,"rb"); h=b""
    while not h.endswith(b"end_header\n"): h+=f.readline()
    nm=[l.split()[-1] for l in h.decode().splitlines() if l.startswith("property")]; n=int(h.decode().split("element vertex ")[1].split()[0]); return np.frombuffer(f.read(n*len(nm)*4),np.float32).reshape(n,-1),{k:i for i,k in enumerate(nm)}
def parts(b):
    mg,v,n,sh,fb,fl,_=struct.unpack("<IIIBBBB",b[:16]); rot=3 if v<3 else 4; o=16; S={}
    for k,w in (("pos",9),("alpha",1),("col",3),("scale",3),("rot",rot),("sh",{0:0,1:9,2:24,3:45}[sh])): S[k]=(o,o+n*w); o+=n*w
    assert o==len(b),(o,len(b),v,sh); return v,n,sh,fb,S
if __name__=="__main__":
    ip,isp,out=sys.argv[1:4]; b1,b2=(int(x) for x in (sys.argv[4:6] or (8,6))); D,c=ply(ip); b=bytearray(gzip.decompress(open(isp,"rb").read())); v,n,sh,fb,S=parts(b); assert n==len(D) and sh==3
    A=np.frombuffer(b,np.uint8); pos=A[slice(*S["pos"])].reshape(n,3,3).astype(np.int32); q=pos[...,0]|pos[...,1]<<8|pos[...,2]<<16; q=np.where(q>=1<<23,q-(1<<24),q)/2**fb; e=np.abs(q-D[:,[c["x"],c["y"],c["z"]]]).max(); assert e<2e-3,("order or axes differ",e)
    H=D[:,[c[f"f_rest_{i+15*k}"] for i in range(15) for k in range(3)]]; old=A[slice(*S["sh"])].reshape(n,45).astype(np.float32)/128-1; C=D[:,[c[f"f_dc_{k}"] for k in range(3)]]; oc=(A[slice(*S["col"])].reshape(n,3)/255.-.5)/.15
    print("version",v,"rms error now: sh1 %.4f sh2-3 %.4f dc %.4f"%(*(np.sqrt(((old-H)[:,s]**2).mean()) for s in (slice(0,9),slice(9,45))),np.sqrt(((oc-C)**2).mean())),"share of coefficients outside +-1: %.4f"%(np.abs(H)>1).mean())
    r=np.random.default_rng(0); st=np.r_[np.full(9,2**(8-b1)),np.full(36,2**(8-b2))].astype(np.float32); x=(H*128+128)/st; new=np.clip(np.floor(x+r.random(x.shape,np.float32))*st,0,255).astype(np.uint8); nc=np.clip(np.floor((C*.15+.5)*255+r.random(C.shape,np.float32)),0,255).astype(np.uint8)
    b[slice(*S["sh"])]=new.tobytes(); b[slice(*S["col"])]=nc.tobytes(); z=gzip.compress(bytes(b),6); open(out,"wb").write(z); nw=new.astype(np.float32)/128-1; print("after: sh1 %.4f sh2-3 %.4f | MB %.1f"%(*(np.sqrt(((nw-H)[:,s]**2).mean()) for s in (slice(0,9),slice(9,45))),len(z)/1e6))

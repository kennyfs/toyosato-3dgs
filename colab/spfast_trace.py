import re,sys,statistics as st
def tr(n): return {int(a):float(x) for a,x in re.findall(r"step\s+(\d+)/\d+.*?psnr=([\d.]+)",open(f"/content/bench/{n}.log",errors="replace").read())}
A,B=tr(sys.argv[1]),tr(sys.argv[2]); k=sorted(set(A)&set(B)); d=[B[i]-A[i] for i in k]
print(len(k),"steps logged; first",[(i,A[i],B[i]) for i in k[:4]],"last",[(i,A[i],B[i]) for i in k[-4:]])
h=k[len(k)//2:]; print("mean psnr, second half: %.3f  %.3f"%(st.mean(A[i] for i in h),st.mean(B[i] for i in h)),"mean diff %.3f sd %.3f"%(st.mean(d),st.pstdev(d)))

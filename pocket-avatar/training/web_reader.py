"""The reader as a file for the browser: python any/web_reader.py NAME OUTDIR -> reader.onnx (weights in 8 bits, widened when loaded), and a check against PyTorch"""
import sys,os; nm,out=sys.argv[1:3]; sys.argv=["x"]; sys.path[:0]=["any","."]
import torch,numpy as np,time; from anynet import *; import anynet,net as _net
k=torch.load(f"any/{nm}.pt",weights_only=True,map_location="cpu"); cpu=torch.device("cpu"); anynet.dev=_net.dev=cpu; anynet._g=anynet._g.cpu(); n=Any(**k["cfg"]).cpu(); n.load_state_dict(k["net"]); n.eval(); n.read.web=True; N=("rest1","v","low","low2","own","tex","tex2","sheet","mouths","cut","part","two")
class R(nn.Module):
    def __init__(s): super().__init__(); s.r=n.read
    def forward(s,K,key): m=s.r(K,key); return tuple(m["part"][1] if q=="part" else m[q] for q in N)
z=np.load("any/try.npz"); K=torch.from_numpy(z["K"]).float().movedim(-1,-3)[None]/255; key=torch.from_numpy(z["key"])[None]; f=f"{out}/reader32.onnx"
torch.onnx.export(R(),(K,key),f,opset_version=18,input_names=["K","key"],output_names=list(N),dynamo=False); print(os.path.getsize(f)//1000,"KB")
import onnxruntime as ort; s=ort.InferenceSession(f,providers=["CPUExecutionProvider"]); t=time.time(); y=s.run(None,{"K":K.numpy(),"key":key.numpy()}); print("CPU",round(time.time()-t,2),"s")
with torch.no_grad(): a=R()(K,key)
print({q:round(float(np.abs(u-v.numpy()).max()),4) for q,u,v in zip(N,y,a)}); np.savez(f"{out}/reader-check.npz",K=K.numpy(),key=key.numpy(),**{"o_"+q:v.numpy() for q,v in zip(N,a)})

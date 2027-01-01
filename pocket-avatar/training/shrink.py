"""Weights of an ONNX file in 8 bits (a scale per row), widened when loaded: python any/shrink.py IN OUT; checks against any/web/reader-check.npz"""
import sys,os; a,b=sys.argv[1:3]; sys.path=[p for p in sys.path if not p.endswith("any")]
import numpy as np,onnx,onnxruntime as ort; from onnx import numpy_helper as h,helper as H
m=onnx.load(a); g=m.graph; new=[]; keep=[]; used={i:(n.op_type,j) for n in g.node for j,i in enumerate(n.input)}
for t in g.initializer:
    x=h.to_array(t); op=used.get(t.name,("",0))[0]
    if x.dtype!=np.float32 or x.size<3000 or op not in("Conv","MatMul","Gemm"): keep.append(t); continue
    f=x.reshape(len(x),-1); q=np.abs(f).max(1)+1e-9; best=q/127; err=np.full(len(q),np.inf)
    for r in np.linspace(.5,1,21): s=(q*r/127)[:,None]; e=((np.clip(np.round(f/s),-127,127)*s-f)**2).sum(1); w=e<err; err[w]=e[w]; best[w]=s[w,0]
    n=t.name; keep+= [h.from_array(np.clip(np.round(f/best[:,None]),-127,127).astype(np.int8).reshape(x.shape),n+"_q"),h.from_array(best.astype(np.float32),n+"_s"),h.from_array(np.zeros(len(best),np.int8),n+"_z")]; new.append(H.make_node("DequantizeLinear",[n+"_q",n+"_s",n+"_z"],[n],axis=0))
nodes=new+list(g.node); del g.node[:]; g.node.extend(nodes); del g.initializer[:]; g.initializer.extend(keep); onnx.save(m,b); print(os.path.getsize(b)//1000,"KB",len(new),"weights")
z=np.load(os.path.dirname(b)+"/reader-check.npz"); s=ort.InferenceSession(b,providers=["CPUExecutionProvider"]); y=s.run(None,{"K":z["K"],"key":z["key"]})
for o,v in zip(s.get_outputs(),y): w=z["o_"+o.name]; print(o.name,v.shape,"rms",round(float(np.sqrt((w**2).mean())),3),"difference",round(float(np.sqrt(((v-w)**2).mean())),4))

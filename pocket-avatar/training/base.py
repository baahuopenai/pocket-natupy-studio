"""The page's own planning code outside the page, without the big movement network (from moves/record.py)."""
import os,sys
TXT=open("moves/record.py").read(); exec(TXT[:TXT.index("def person(n):")].replace("from gentle import breathe",""))
import mouth
q5=np.array(json.load(open(P+"m/mouth.json"))["lips"],np.float32).reshape(-1,5); USE=list(range(100))+[103,104,105]
ring=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),"../moves/ring.npy"))
def five(raw): x=raw[...,USE].astype(np.float32); return np.concatenate([x@q5[:103]+q5[103],x@ring[:103,None]+ring[103]],-1)
_so=ort.SessionOptions(); _so.intra_op_num_threads=1; _so.inter_op_num_threads=1; sess=lambda n:ort.InferenceSession(f"models/web/{n}.onnx",_so,providers=["CPUExecutionProvider"])
class Moments:
    """Recorded movement, put onto any face the way a conversation does it."""
    def __init__(s):
        fs=sorted(glob.glob("moves/data-*.npz")); d=[np.load(f) for f in fs]; s.y=np.concatenate([q["y"] for q in d]).astype(np.float32); s.f=np.concatenate([five(q["lips"][:,25:105]) for q in d]); s.loud=np.concatenate([q["loud"][:,25:105] for q in d])
    def windows(s,a,n,R,firm=0.0):
        """n x 80 pictures of control points for avatar a (pa.WebAvatar that knows its points)"""
        out=[]
        for _ in range(n):
            i=int(R.integers(len(s.y))); random.seed(int(R.integers(1<<30))); L=pa.Live(a); L.begin(None,0,arr(np.zeros(0,np.float32)),0); v=np.convolve((s.loud[i]>.004).astype(np.float32),np.ones(9)/9,"same"); v=.12+.88*np.clip(v*1.6,0,1).astype(np.float32)
            r=L.accept(arr(s.y[i].ravel()),80,arr(v),arr(s.f[i]) if R.random()<.9 else None,firm); out.append(np.asarray(r["kp_d"]).reshape(-1,21,3)); ks=np.asarray(r["kp_s"]).reshape(-1,21,3)[:1]
        return ks,np.concatenate(out)

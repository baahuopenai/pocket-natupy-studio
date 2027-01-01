"""The general model as files for the browser: python any/ship.py NAME -> darlow/gnm/web/public/photo/m/{one-HASH.json,.data,reader-HASH.onnx} and src/photo/one.ts"""
import sys,os,subprocess,glob,hashlib,shutil,json; nm=sys.argv[1]; W="../darlow/gnm/web/"; M=W+"public/photo/m/"; T="any/ship"; os.makedirs(T,exist_ok=True); P="tv/bin/python"
def run(*a): print(subprocess.run(a,check=True,capture_output=True,text=True).stdout.strip())
from concurrent.futures import ThreadPoolExecutor as E
with E(2) as p: list(p.map(lambda a:run(*a),[(P,"any/pack.py",nm,"any/try.npz",sys.argv[2] if len(sys.argv)>2 else "../people2/mara.png",T),(P,"any/web_reader.py",nm,T)]))
run(P,"any/shrink.py",T+"/reader32.onnx",T+"/reader.onnx")
for f in glob.glob(M+"one-*")+glob.glob(M+"reader-*"): os.remove(f)
def put(src,kind,end):
    b=open(src,"rb").read(); h=hashlib.sha256(b).hexdigest(); f=f"{kind}-{h[:8]}.{end}"; open(M+f,"wb").write(b); return f"['photo/m/{f}', {len(b)}, '{h}'"
o=[f"  one: {put(T+'/model.json','one','json')}, 'cpu'],",f"  one_: {put(T+'/model.bin','one','data')}, 'cpu'],",f"  reader: {put(T+'/reader.onnx','reader','onnx')}, 'NCHW'],"]
open(W+"src/photo/one.ts","w").write("// Written by outside/any/ship.py: the light painter for every picture and its reader (outside/any).\nexport const ONE = {\n"+"\n".join(o)+"\n} as const;\n"); print("\n".join(o))

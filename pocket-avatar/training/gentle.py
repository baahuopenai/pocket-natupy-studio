"""Leaves the graphics chip to the people at this Mac: after each short piece of work a pause, so that ours takes about SHARE of it.
from gentle import breathe; breathe() after every step. Stop file: outside/PAUSE"""
import os,time,torch
SHARE=float(os.environ.get("SHARE","0.33")); _t=[time.time()]; H=os.path.dirname(os.path.abspath(__file__))
def breathe():
    if SHARE>=1 and not os.path.exists(H+"/PAUSE"): return
    (torch.cuda if torch.cuda.is_available() else torch.mps).synchronize(); d=time.time()-_t[0]; time.sleep(min(3,d*(1/SHARE-1)))
    while os.path.exists(H+"/PAUSE"): time.sleep(5)
    _t[0]=time.time()

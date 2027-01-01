"""Where every spot of picture b is found in picture a (both 512 x 512), and how sure that is."""
import cv2,numpy as np
dis=lambda:(lambda d:(d.setUseSpatialPropagation(True),d.setFinestScale(1),d)[-1])(cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)); yy,xx=np.mgrid[0:512,0:512].astype(np.float32)
def path(a,b): # where each spot of b is in a, and how sure that is
    ga,gb=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),cv2.cvtColor(b,cv2.COLOR_RGB2GRAY); f=dis().calc(gb,ga,None); w=dis().calc(ga,gb,None); back=cv2.remap(w,xx+f[...,0],yy+f[...,1],cv2.INTER_LINEAR); e=np.linalg.norm(f+back,axis=2); c=cv2.remap(a,xx+f[...,0],yy+f[...,1],cv2.INTER_LINEAR); d=np.abs(cv2.GaussianBlur(c.astype(np.float32),(0,0),2)-cv2.GaussianBlur(b.astype(np.float32),(0,0),2)).mean(2)
    sure=np.exp(-(e/1.5)**2)*np.exp(-(d/14)**2); q=lambda z:cv2.resize(z,(128,128),interpolation=cv2.INTER_AREA); return q(f).astype(np.float16),(q(sure.astype(np.float32))*255).astype(np.uint8)

"""Where every spot of a mouth lies in each of a person's eight looks, measured on the pictures."""
import cv2,numpy as np
PADS=24; tip=lambda k:np.clip(np.floor((k[17:21,:2].mean(0)+1)*128-np.array([80,56])/2+.5),0,256-np.array([80,56])).astype(int) # the same corner as anynet.corner
cut=lambda im,at:cv2.copyMakeBorder(im,PADS,PADS,PADS,PADS,cv2.BORDER_REPLICATE)[2*at[1]:2*at[1]+112+2*PADS,2*at[0]:2*at[0]+160+2*PADS]
def lips8(K,key,Y,d,fine=5): # where every spot of the mouth lies in each of the eight looks, measured on the pictures: offset (in -1..1) and how sure, per cell of 2 x 2
    grey=lambda q:cv2.cvtColor(q,cv2.COLOR_RGB2GRAY); D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); D.setUseSpatialPropagation(True); D.setFinestScale(1); D.setVariationalRefinementIterations(fine); H,W=112+2*PADS,160+2*PADS; yy,xx=np.mgrid[0:H,0:W].astype(np.float32); A=[tip(k) for k in key]; C=[np.ascontiguousarray(cut(k.transpose(1,2,0),a)) for k,a in zip(K,A)]; G=[grey(c) for c in C]; bl=lambda q:cv2.GaussianBlur(q.astype(np.float32),(0,0),2); in_=lambda q:cv2.resize(q[PADS:-PADS,PADS:-PADS],(80,56),interpolation=cv2.INTER_AREA); O,S=np.zeros((len(Y),8,2,56,80),np.float32),np.zeros((len(Y),8,56,80),np.float32)
    for i,(y,k) in enumerate(zip(Y,d)):
        at=tip(k); b=np.ascontiguousarray(cut(y.transpose(1,2,0),at)); gb=grey(b); bb=bl(b)
        for j in range(8):
            f=D.calc(gb,G[j],None); w=D.calc(G[j],gb,None); m=(xx+f[...,0],yy+f[...,1]); e=np.linalg.norm(f+cv2.remap(w,*m,cv2.INTER_LINEAR),axis=2); q=np.abs(bl(cv2.remap(C[j],*m,cv2.INTER_LINEAR))-bb).mean(2); O[i,j]=(in_(f).transpose(2,0,1)+2*(A[j]-at)[:,None,None])/256; S[i,j]=in_(np.exp(-(e/1.5)**2)*np.exp(-(q/14)**2))
    return dict(off8=O,sure8=np.sqrt(S))
def maps(K,key): # once per picture, as the browser does it (web/src/photo/maps.ts): from look 0 and from look 3 (the talking mouth) to all eight. Holes, where the pictures do not show the same thing, are filled from round about -> 2,8,2,56,80 and how sure 2,8,56,80
    q=lips8(K,key,np.stack([K[0],K[3]]),key[[0,3]],0); f,s=q["off8"],q["sure8"]; w=s**2+1e-4; box=lambda x:cv2.blur(cv2.blur(x,(9,9),borderType=cv2.BORDER_CONSTANT),(9,9),borderType=cv2.BORDER_CONSTANT); o=f.copy()
    for r in range(2):
        for j in range(8): d=box(w[r,j]); o[r,j]=f[r,j]*s[r,j]+np.stack([box(f[r,j,c]*w[r,j])/d for c in (0,1)])*(1-s[r,j])
    return o,s

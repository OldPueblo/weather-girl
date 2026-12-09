import cv2, numpy as np
def key(f):
    x=f.astype(np.float32); b,g,r=x[...,0],x[...,1],x[...,2]
    d=g-np.maximum(r,b)
    a=1-np.clip((d-18)/45,0,1)
    a=cv2.GaussianBlur(a,(3,3),0)
    g2=np.minimum(g,np.maximum(r,b)*1.02)
    return np.clip(np.stack([b,g2,r],-1),0,255).astype(np.uint8),(a*255).astype(np.uint8)
def stacked(f,crop):
    x0,y0,x1,y1=crop; c,a=key(f[y0:y1,x0:x1])
    return np.vstack([c,cv2.cvtColor(a,cv2.COLOR_GRAY2BGR)])

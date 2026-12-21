"""Residual CPU correction for RGB Enhance after Studio DeLight. No model calls."""
import os
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps
from skin_finish import _mesh, _gray, _blur

def forehead_gain(gap):
    # A small difference keeps facial depth. Large differences are capped per side.
    return float(np.sign(gap)*np.clip((abs(gap)-5)*.49,0,12))

def adapt(camera, portrait):
    if portrait.mode!='RGB':
        return portrait,dict(status='skip alpha')
    camera=ImageOps.exif_transpose(camera).convert('RGB')
    camera.thumbnail((1440,1440),Image.Resampling.LANCZOS)
    src=np.asarray(camera)
    rgb=np.asarray(portrait)
    p,q=_mesh(rgb),_mesh(src)
    if p is None or q is None or min(len(p),len(q))<478:
        return portrait,dict(status='skip landmarks')
    h,w=rgb.shape[:2]
    a,b=p[[468,473]]
    d=float(np.linalg.norm(b-a))
    sd=float(np.linalg.norm(q[468]-q[473]))
    if not (0.10*w<d<.4*w and sd>40 and b[0]>a[0]):
        return portrait,dict(status='skip scale')
    ids=[33,133,362,263,468,473,1,61,291,152,98,327,50,280,10]
    M,_=cv2.estimateAffinePartial2D(q[ids],p[ids],method=cv2.LMEDS)
    if M is None:
        return portrait,dict(status='skip mapping')
    err=np.linalg.norm(q[ids]@M[:,:2].T+M[:,2]-p[ids],axis=1)
    if np.median(err)>.085*d or np.max(err)>.23*d:
        return portrait,dict(status='skip geometry')
    yy,xx=np.indices((h,w),dtype='f')
    u=(b-a)/d
    cx,cy=(a+b)/2
    x=((xx-cx)*u[0]+(yy-cy)*u[1])/d
    y=((yy-cy)*u[0]-(xx-cx)*u[1])/d
    def ramp(v):
        t=np.clip(v,0,1)
        return t*t*(3-2*t)
    def hull(ids):
        m=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(m,cv2.convexHull(np.rint(p[ids]).astype('i')),1)
        return m
    def inside(m):
        return cv2.distanceTransform(m.astype('uint8'),cv2.DIST_L2,5)/d
    face=hull([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109])
    protected=np.zeros_like(face)
    for region in ([33,160,158,133,153,144,145,159],[263,387,385,362,380,373,374,386],
                   [70,63,105,66,107,55,65,52,53,46],[300,293,334,296,336,285,295,282,283,276],
                   [61,39,0,269,291,321,17,91],[98,97,2,326,327,168]):
        protected |= hull(region)
    L=_gray(rgb)
    R,G,B=rgb.astype('f').transpose(2,0,1)
    skin=(R-G>8)&(R-B>14)&(G>B-6)&(L>55)&(R<254)
    clear=ramp((inside(1-protected)-.04)/.08)*ramp(inside(skin)/.055)*ramp(inside(face)/.09)
    forehead=clear*ramp((-y-.28)/.16)*ramp((y+.85)/.16)*ramp((.82-abs(x))/.17)
    levels=[]
    for side in (-1,1):
        sample=L[(forehead>.65)&(abs(x-.38*side)<.19)&(abs(y+.56)<.115)]
        levels.append(float(np.median(sample)) if sample.size>.018*d*d else None)
    gain=forehead_gain(levels[0]-levels[1]) if None not in levels else 0.
    light=forehead*gain*np.tanh(x/.21)
    # Match only the fine camera band. Exclude sun boundaries, JPEG edges and hair.
    original=_gray(src)
    sigma=max(.40,.0045*sd)
    fine=_blur(original,sigma)-_blur(original,2.8*sigma)
    slope=np.abs(_blur(original,sigma)-_blur(original,.05*sd))
    safe=ramp((14-slope)/10)*ramp((7-abs(fine))/4)*ramp((original-48)/35)*ramp((242-original)/25)
    def warp(v):
        return cv2.warpAffine(v,M,(w,h),flags=cv2.INTER_LINEAR)
    band=warp(fine)
    cheeks=ramp((abs(x)-.27)/.16)*ramp((.93-abs(x))/.18)*ramp((y-.21)/.16)*ramp((.69-y)/.16)
    field=np.maximum(forehead,cheeks*clear)
    weight=field*warp(safe)*ramp((11-abs(_blur(L,1)-_blur(L,.045*d)))/8)
    # Remove existing correlated detail before adding residual to avoid double sharpening.
    def high(v):
        return v-_blur(v,.021*d)
    target=high(band)
    current=high(L)
    use=weight>.45
    amp=0.
    if np.count_nonzero(use)>.04*d*d:
        strength=float(np.mean(target[use]**2))
        if strength>.18:
            existing=float(np.mean(current[use]*target[use])/strength)
            amp=float(np.clip(2.06-existing,0,1.18))
    transfer=weight*np.clip(band*amp,-4,4)
    # Reduce broad camera compression patterns while keeping the finer signal.
    mottling=_blur(L,.016*d)-_blur(L,.045*d)
    residual=field*(transfer-_blur(transfer,.045*d)-.38*np.clip(mottling,-4,4)*weight)
    delta=np.rint(light+residual)
    out=np.clip(rgb.astype('f')+delta[:,:,None],0,255).astype('uint8')
    assert not np.any(delta[(protected==1)|(face==0)])
    return Image.fromarray(out),dict(status='corrected',forehead=levels,gain=gain,texture_gain=amp,
         changed=int(np.count_nonzero(delta)),texture_pixels=int(np.count_nonzero(np.rint(residual))),
         max_delta=int(abs(delta).max()))

def finish_adaptive(source,selected):
    path=Path(selected)
    temp=path.with_suffix('.adaptive.png')
    try:
        with Image.open(source) as camera,Image.open(path) as portrait:
            result,stats=adapt(camera,portrait)
            dpi=portrait.info.get('dpi',(300,300))
        if stats.get('changed'):
            result.save(temp,format='PNG',dpi=dpi)
            os.replace(temp,path)
        return stats
    finally:
        temp.unlink(missing_ok=True)

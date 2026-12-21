"""CPU finishing for local direct RGB portraits. Never warp the generated portrait."""
import logging
import os
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

def _mesh(rgb):
    import mediapipe as mp
    from pipelines.phase2_planner import _get_mediapipe_landmarker
    model = _get_mediapipe_landmarker()
    if model is None:
        return None
    data = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = model.detect(data)
    if not result.face_landmarks:
        return None
    return np.array([(p.x*rgb.shape[1], p.y*rgb.shape[0])
                     for p in result.face_landmarks[0]], np.float32)

def _blur(a, sigma):
    return cv2.GaussianBlur(a, (0, 0), sigma)

def _gray(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

def refine(camera, portrait):
    camera = ImageOps.exif_transpose(camera).convert('RGB')
    camera.thumbnail((1440,1440), Image.Resampling.LANCZOS)
    src = np.asarray(camera)
    rgb = np.asarray(portrait.convert('RGB'))
    p, q = _mesh(rgb), _mesh(src)
    if p is None or q is None or min(len(p),len(q)) < 478:
        return portrait, {'status':'no reliable landmarks'}
    h,w = rgb.shape[:2]
    a,b = p[468],p[473]
    d = float(np.linalg.norm(b-a))
    sd = float(np.linalg.norm(q[468]-q[473]))
    if not (0.10*w < d < 0.4*w and sd>40 and b[0]>a[0]):
        return portrait, {'status':'unsupported scale'}
    anchors=[33,133,362,263,468,473,1,61,291,152,98,327,50,280,10]
    matrix,_ = cv2.estimateAffinePartial2D(q[anchors], p[anchors], method=cv2.LMEDS)
    if matrix is None:
        return portrait, {'status':'unreliable mapping'}
    error=np.linalg.norm(q[anchors]@matrix[:,:2].T+matrix[:,2]-p[anchors],axis=1)
    if np.median(error)>.085*d or np.max(error)>.23*d:
        return portrait, {'status':'geometry mismatch'}
    def mask(ids):
        m=np.zeros((h,w),np.uint8)
        cv2.fillConvexPoly(m,cv2.convexHull(np.rint(p[ids]).astype(np.int32)),1)
        return m
    oval=mask([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,
               378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109])
    protect=np.zeros_like(oval)
    for ids in ([33,160,158,133,153,144,145,159],[263,387,385,362,380,373,374,386],
                [70,63,105,66,107,55,65,52,53,46],[300,293,334,296,336,285,295,282,283,276],
                [61,39,0,269,291,321,17,91],[98,97,2,326,327]):
        protect |= mask(ids)
    distance=lambda m:cv2.distanceTransform(m,cv2.DIST_L2,5)
    feature=distance(1-protect)
    fade=np.clip((feature/d-.015)/.082,0,1)
    inner=np.clip(distance(oval)/(.13*d),0,1)
    yy,xx=np.mgrid[:h,:w].astype('f')
    u=(b-a)/d
    cx,cy=(a+b)/2
    x=((xx-cx)*u[0]+(yy-cy)*u[1])/d
    y=((yy-cy)*u[0]-(xx-cx)*u[1])/d
    def bell(x,y,rx,ry):
        return np.exp(-.5*((x/rx)**2+(y/ry)**2))
    R,G,B=rgb.astype('f').transpose(2,0,1)
    skin=((R-G>10)&(R-B>18)&(R>65)&(G>B-6)).astype('uint8')
    skin_soft=np.clip(distance(skin)/(.07*d),0,1)
    face=inner*fade*skin_soft
    luma=_gray(rgb)
    def pair(x0,y0,rx,ry):
        vals=[]
        for side in [-1,1]:
            choose=((x-side*x0)/rx)**2+((y-y0)/ry)**2<1
            samples=luma[choose & (face>.35)]
            vals.append(float(np.median(samples)) if samples.size>20 else None)
        return vals
    eyes=pair(.51,.225,.18,.086)
    cheeks=pair(.62,.49,.19,.16)
    def fill(pair,cap):
        return 0 if None in pair else np.clip((pair[0]-pair[1])*.42,-cap,cap)
    cheek=fill(cheeks,22)
    eye=fill(eyes,16)
    correction=cheek*(bell(x-.63,y-.5,.32,.30)-bell(x+.63,y-.5,.32,.30)*.69)
    correction+=eye*(bell(x-.53,y-.06,.34,.2)-bell(x+.53,y-.06,.34,.2)*.43)
    # Retain local modeling but compress small bright hotspots.
    correction-=np.clip((_blur(luma,2)-_blur(luma,.16*d)-5)*.34,0,8)
    correction+=np.clip((148-_blur(luma,.10*d))*.10,0,5)
    # Transfer only the camera's band-pass signal. Reject hard edges and JPEG ringing.
    original=_gray(src)
    fine=_blur(original,max(.55,.005*sd))-_blur(original,max(1.65,.025*sd))
    fine*=np.exp(-np.square(fine/10))
    detail=cv2.warpAffine(fine,matrix,(w,h),flags=cv2.INTER_CUBIC)
    texture=np.clip((feature/d-.075)/.11,0,1)*np.clip((inner-.4)/.6,0,1)
    texture*=np.exp(-np.square((_blur(luma,1)-_blur(luma,.044*d))/12))
    # Suppress the small regular decoder pattern without blurring features.
    micro=luma-_blur(luma,.82)
    change=face*(np.clip(correction,-18,24)+texture*(np.clip(detail*1.13,-5,5)-.47*micro))
    # Only a tapered, skin-connected zone below the jaw can receive neck fill.
    nx=((xx-p[152,0])*u[0]+(yy-p[152,1])*u[1])/d
    ny=((yy-p[152,1])*u[0]-(xx-p[152,0])*u[1])/d
    neck_zone=(np.abs(nx)<.68-.48*np.maximum(0,ny)) & (ny>-.23)&(ny<1.04)
    neck=neck_zone & (oval==0) & (skin==1)
    count,labels=cv2.connectedComponents(neck.astype('uint8'))
    center=labels[(abs(nx)<.15)&(ny>.12)&(ny<.30)]
    if center.size and np.count_nonzero(center)>.7*center.size:
        label=int(np.bincount(center[center>0]).argmax())
        neck_mask=np.clip(distance((labels==label).astype('uint8'))/(.115*d),0,1)
        mid=luma[(neck_mask>.7)&(ny>.13)&(ny<.56)]
        lower=luma[(face>.65)&(y>1.08)&(y<1.42)]
        if len(mid)>40 and len(lower)>40:
            gap=np.clip(np.median(lower)-np.median(mid)-12,0,55)
            light=np.clip(.34*gap+.21*(np.median(mid)-_blur(luma,.085*d)),0,19)
            change+=neck_mask*light*bell(nx,ny-.3,.67,.50)
    dst=np.clip(np.rint(rgb.astype('f')+change[:,:,None]),0,255).astype('uint8')
    prior={'under_eyes':eyes,'cheeks':cheeks}
    luma=_gray(dst)
    after={'under_eyes':pair(.51,.225,.18,.086),'cheeks':pair(.62,.49,.19,.16)}
    return Image.fromarray(dst),dict(status='finished',before=prior,after=after,
        changed=int(np.count_nonzero(np.any(dst!=rgb,axis=2))),mapping_median_px=round(float(np.median(error)),2))

def finish_local(source, selected):
    selected=Path(selected)
    tmp=selected.with_suffix('.finishing.png')
    try:
        with Image.open(source) as raw, Image.open(selected) as old:
            if old.mode!='RGB':
                return
            new,stats=refine(raw,old)
            dpi=old.info.get('dpi',(300,300))
        if stats['status']=='finished':
            new.save(tmp,format='PNG',dpi=dpi)
            os.replace(tmp,selected)
        logging.getLogger(__name__).info('Local skin finishing %s',stats['status'])
    except Exception:
        logging.getLogger(__name__).exception('Keeping original Studio export')
    finally:
        tmp.unlink(missing_ok=True)

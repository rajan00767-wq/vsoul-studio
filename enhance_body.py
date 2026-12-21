"""Single-photo Enhance conditioning. Never use a generated donor or a mirrored garment."""
import hashlib
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2
from PIL import Image, ImageOps
from skin_finish import _mesh

MODEL_SHA='59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a'
@lru_cache(maxsize=1)
def _pose():
    import mediapipe as mp
    task=Path(__file__).with_name('pose_landmarker_lite.task')
    buf=task.read_bytes()
    if hashlib.sha256(buf).hexdigest()!=MODEL_SHA:
        raise ValueError('Unexpected pose model')
    t=mp.tasks
    opt=t.vision.PoseLandmarkerOptions(base_options=t.BaseOptions(model_asset_buffer=buf,delegate=t.BaseOptions.Delegate.CPU),num_poses=2,output_segmentation_masks=True,min_pose_detection_confidence=.35,min_pose_presence_confidence=.4)
    return t.vision.PoseLandmarker.create_from_options(opt)

def _smooth(t):
    a=np.clip(t,0,1)
    return a*a*(3-2*a)

def prepare(image):
    import mediapipe as mp
    photo=ImageOps.exif_transpose(image).convert('RGB')
    thumb=photo.copy()
    thumb.thumbnail((1280,1280),Image.Resampling.LANCZOS)
    rgb=np.asarray(thumb)
    h,w=rgb.shape[:2]
    def skip(reason):
        return image,dict(action='unchanged',reason=reason)
    face=_mesh(rgb)
    if face is None or len(face)<478:
        return skip('unreliable facial landmarks')
    fw=float(np.linalg.norm(face[234]-face[454]))
    cx,cy=map(float,face[[468,473]].mean(axis=0))
    chin=float(face[152,1])
    remaining=h-1-chin
    if fw<65 or remaining<.48*fw:
        return skip('insufficient visible torso or resolution')
    pred=_pose().detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=rgb))
    if len(pred.pose_landmarks)!=1:
        return skip('ambiguous shoulders')
    points=pred.pose_landmarks[0]
    a,b=points[12],points[11]
    dx=(b.x-a.x)*w
    dy=(b.y-a.y)*h
    sy=(a.y+b.y)*h/2
    if (min(a.visibility,b.visibility)<.8 or not 1.12*fw<dx<2.65*fw or
        not chin<sy<h or not a.x*w<cx<b.x*w or abs(dy)>.30*dx):
        return skip('uncertain shoulder span')
    mask=pred.segmentation_masks[0].numpy_view().squeeze()
    # Preserve real space around the crown. No invented hair or side margins.
    rows=np.flatnonzero((mask>.36).sum(axis=1)>max(4,.055*fw))
    if not rows.size:
        return skip('no foreground')
    top_limit=max(0.,min(float(rows[0]),float(face[10,1]))-.15*fw)
    W,H=672,880
    unit=min((w-1)/(W-1),fw/255)
    # Avoid a close crop cutting hair, sleeves or an already well-framed portrait.
    if unit*W<.98*w:
        upper=mask[:min(h,int(sy+.10*fw))]
        xs=np.where((upper>.40).sum(axis=0)>max(4,.045*fw))[0]
        if xs.size:
            unit=max(unit,min((w-1)/(W-1),2*(max(cx-xs.min(),xs.max()-cx)+.05*fw)/W))
    left=float(np.clip(cx-(W-1)*unit/2,0,max(0,w-1-(W-1)*unit)))
    top=min(top_limit,max(0.,cy-.36*H*unit))
    # If most of the shirt is missing do not fabricate it. Prefer the real crop.
    total=(H-1)*unit
    # Use a little more vertical cloth when extra camera headroom can be
    # exchanged for a better eye line. Keep at least the measured crown margin.
    if top+total>h-1 and top>0:
        top=min(top,max(0.,h-1-total+.15*(remaining-.10*fw)))

    missing=max(0.,top+total-(h-1))
    start=chin+.10*fw
    avail=h-1-start
    if missing>min(.22*avail,.16*fw) or avail<.30*fw:
        return skip('insufficient cloth for the requested canvas')
    if missing>1:
        bottom=mask[int(h-.11*fw):,max(0,int(cx-.39*fw)):min(w,int(cx+.39*fw))]
        if not bottom.size or np.mean(bottom>.65)<.85:
            return skip('uncertain lower garment boundary')
    # Camera perspective and occlusion can masquerade as yaw. Correct only a
    # bounded part of the measured lateral offset and shoulder tilt below the jaw.
    shift=float(np.clip((a.x+b.x)*w*.5-cx,-.085*fw,.085*fw)*.68)
    slope=float(np.clip(dy/dx,-.09,.09)*.56)
    if abs(shift)<.024*fw:shift=0.
    if abs(slope)<.023:slope=0.
    if sy-chin<.22*fw or min(a.x,1-b.x)<.015:
        shift=slope=0.
    if not (shift or slope or missing>1 or unit*W<.94*w or top>.04*h):
        return skip('already framed')
    yy,xx=np.indices((H,W),dtype='f')
    X=left+xx*unit
    Y=top+yy*unit
    # Spread the extra length through low-change rows. Buttons and plaid edges
    # resist stretching. The monotonic sampling path never duplicates a panel.
    if missing>0:
        first=int(np.ceil(start))
        lum=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype('f')
        band=lum[first:,max(0,int(cx-.78*fw)):min(w,int(cx+.78*fw))]
        energy=np.mean(np.abs(np.diff(band,axis=0)),axis=1)
        weight=1/(1+energy/max(1.,float(np.median(energy))))
        weight*=.12+.88*_smooth(np.arange(len(weight))/(.15*fw))
        weight=np.minimum(weight,1.45*weight.mean())
        length=np.r_[0,np.cumsum(weight/weight.sum()*missing)]
        src=np.arange(first,h)
        Y=np.where(Y>=first,np.interp(Y,src+length,src),Y).astype('f')
    body=_smooth((Y-chin-.025*fw)/max(.47*fw,sy-chin))
    side=_smooth(np.minimum(X,w-1-X)/(.33*fw))
    dy_map=slope*np.clip(X-cx,-.85*fw,.85*fw)*body*_smooth((h-1-Y)/(.4*fw))
    mx=X+body*side*shift
    my=Y+dy_map
    # Reject folds or severe local squeezing, including at sleeve boundaries.
    jac=(np.diff(mx,axis=1)[:-1]*np.diff(my,axis=0)[:,:-1]
         -np.diff(mx,axis=0)[:,:-1]*np.diff(my,axis=1)[:-1])
    if not np.isfinite(jac).all() or np.min(jac)<.40*unit*unit:
        return skip('unsafe garment mapping')
    if np.min(np.diff(mx,axis=1))<.45*unit or np.min(np.diff(my,axis=0))<.4*unit:
        return skip('unsafe fabric distortion')
    if mx.min()<-.01 or mx.max()>w-.95 or my.min()<-.01 or my.max()>h-.95:
        return skip('outside camera bounds')
    ox=(mx+.5)*(photo.width/w)-.5
    oy=(my+.5)*(photo.height/h)-.5
    result=cv2.remap(np.asarray(photo),ox.astype('f'),oy.astype('f'),cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
    change=bool(shift or slope)
    baseline_eye=(cy-top)/total
    if not .27<baseline_eye<.47:
        return skip('unsupported framing')

    stats=dict(action='align' if change else 'frame',extended=bool(missing>1),
               extension_px=round(missing/unit,1),shift_px=round(-shift/unit,2),
               tilt_correction_deg=round(float(np.degrees(np.arctan(slope))),2),
               eye_pct=round((cy-top)/total*100,2),head_protected=bool(np.all(body[Y<=chin]==0)))
    return Image.fromarray(result),stats


def condition(image, batch=False):
    if batch:
        return image, {'action':'unchanged','reason':'bulk'}
    try:
        return prepare(image)
    except Exception as exc:
        # A failed local measurement must never result in a partial warp.
        import logging
        logging.getLogger(__name__).warning('Camera alignment unavailable (%s)',type(exc).__name__)
        return image, {'action':'unchanged','reason':'measurement unavailable'}

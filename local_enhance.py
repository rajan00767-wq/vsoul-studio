"""Single-photo and batch enhancement for this desktop build only."""
from pathlib import Path
import asyncio
import re
import secrets
import time
from uuid import uuid4
from fastapi import HTTPException
from PIL import Image, ImageOps

from api import session_ownership as sessions, client_uniform
import job_store as store
from local_policy import verify_local


async def enqueue(request, response, upload, filename, background, factor, priority):
    if not client_uniform.enabled() or not store.health_check():
        raise HTTPException(503, "Local queue unavailable")
    if store.queue_length() >= 20:
        raise HTTPException(503, "Local queue full")
    await asyncio.to_thread(verify_local)
    token, fresh = sessions.mint_or_reuse_token(request.cookies.get(sessions.COOKIE_NAME))
    salt = secrets.token_hex(16)
    jid = str(uuid4())
    path = Path('uploads') / (jid + '_' + upload.filename)
    stem = re.sub(r'[^a-zA-Z0-9 _.-]', '_', Path(filename or 'portrait').stem).strip(' .')[:72]
    name = (stem or 'portrait') + '.png'
    job = dict(job_id=jid, status='queued', progress=0, stage='queued', message='Job queued',
               input_path=str(path), original_filename=name, output_path=None,
               owner_session_salt=salt, owner_session_hash=sessions.hash_token(token, salt),
               metadata=dict(type='local_enhance', engine='qwen-image-edit', client_direct=True,
                             background_color=background, upscale_factor=factor, steps=4,
                             original_filename=name, batch=priority=='bulk'), _ts=time.time())
    data = await upload.read()
    await asyncio.to_thread(path.write_bytes, data)
    try:
        pos = await asyncio.to_thread(store.submit_public_uniform, jid, job, priority)
    except store.JobStoreUnavailable:
        raise HTTPException(503, "Queue submission unconfirmed")
    if fresh:
        response.set_cookie(sessions.COOKIE_NAME, sessions.issue_cookie_value(token, int(time.time())),
                            httponly=True, samesite='lax', max_age=sessions.SESSION_MAX_AGE_SECONDS)
    return dict(job_id=jid, status='queued', queue_position=pos, poll_url='/api/job/'+jid)


def portrait_prompt(light, *, batch=False):
    """Studio framing plus per-photo guidance. The source remains the identity reference."""
    if batch:
        pose = (
            'Neutral uniform lighting. Photograph the same person at eye level, looking naturally into the lens. '
            'Keep the original face, smile, skin tone, hair, accessories and clothing. Preserve the prepared '
            'head size, full hair outline, shoulder width and upper chest. Center the face, eyes 36 percent '
            'from the top. Keep the chin neutral, head upright and shoulders relaxed, square to camera. ')
    else:
        pose = (
            'Neutral uniform lighting. Make an eye-level, straight-on studio portrait of the same person. '
            'Keep the prepared pose with relaxed shoulders facing the camera. Retain the original build, '
            'shoulder width and neck length. Preserve the same clothing and accessories, including the exact '
            'neckline, seams, pocket placement, buttons, markings and natural asymmetry of the folds. '
            'Continue visible fabric naturally to the lower frame edge. '
            'Preserve exact facial features, expression, complexion, hairstyle and hairline. '
            'Keep the head upright and chin neutral, with natural eye contact into the lens. '
            'Maintain the prepared head size, full hair outline, both shoulders and upper chest. '
            'Center the face with eyes 36 percent from the top. ')
    prompt = pose + (
        'Focus equally on both eyes. Retain iris color, pupil shape, eyelids, lashes and natural catchlights. '
        'Keep real skin texture, fine hair and fabric detail. Use a broad frontal softbox and soft fill '
        'near the lens, with gentle depth under the chin and matching light on the neck and clothing. ')
    if light:
        if light.get('sunlight'):
            prompt += ('Diffuse direct sunlight on the hairline, forehead, nose and cheeks. '
                       'Preserve highlight detail without whitening skin. ')
        if light.get('shadows') or light.get('sunlight'):
            prompt += ('Lift cast shadows under both brows and eyes while keeping natural eyelid contours. ')
        regions = [k for k in ('forehead','brow','cheek') if light.get('gaps',{}).get(k,0)>=20]
        if regions:
            prompt += 'Balance the darker and brighter sides across the ' + ' and '.join(regions) + ' areas.'
    return prompt.strip()



def backdrop_instruction(background):
    """Supply the selected hue before the shared pipeline's generic color hint."""
    import colorsys
    rgb = tuple(map(int, background.split(',')))
    code = '#%02X%02X%02X' % rgb
    h, s, v = colorsys.rgb_to_hsv(*(x / 255 for x in rgb))
    hues = ('red','orange','yellow','yellow-green','green','spring green',
            'cyan','azure blue','blue','violet','magenta','rose')
    if s < .08:
        name = 'neutral gray'
    else:
        tone = 'dark' if v < .4 else 'vivid saturated' if s > .75 else 'muted' if s < .4 else 'rich'
        name = tone + ' ' + hues[round(h * 12) % 12]
    name = {'#047EF6':'vivid saturated blue', '#FFFFFF':'pure white',
            '#000000':'pure black', '#77BF91':'soft green', '#DD6A61':'coral red'}.get(code, name)
    return (f'BACKGROUND: Replace the entire background with solid {name} {code} RGB{rgb}. '
            'Use this exact flat color to every edge and through all gaps between curls and hair strands. '
            'Keep it unlit, seamless and uniform, without gradients, shadows or color spill. ')


def refine_hair_gaps(source, old, alpha):
    """Recover chromatic backdrop seen through dark hair even in opaque matte islands."""
    import cv2
    import numpy as np
    h, w = alpha.shape
    if old.max() - old.min() < 30 or old.max() < 100:
        return alpha
    y, x = np.ogrid[:h, :w]
    outer = (y < .71*h) & ((abs(x-w/2) > .16*w) | (y < .22*h))
    # Require both dark strands and a local sample of the decoded backdrop.
    distance = np.linalg.norm(source-old, axis=2)
    radius = max(4, round(w*.025))
    def nearby(mask):
        return cv2.boxFilter(mask.astype(np.float32), -1, (2*radius+1,)*2)
    hair = nearby(source.max(axis=2)<85) > .12
    seed = nearby(distance<35) > .003
    # Estimate partial coverage on the colour line between hair and backdrop.
    dark = np.array([29,24,22],np.float32)
    line = old-dark
    fraction = np.clip(((source-dark)*line).sum(axis=2)/(line@line),0,1)
    residual = np.linalg.norm(source-dark-fraction[...,None]*line,axis=2)
    match = np.clip((24-residual)/12,0,1)*np.clip((fraction-.25)/.30,0,1)
    coverage = np.clip((.875-fraction)/.875,0,1)
    corrected = alpha - match*np.maximum(alpha-coverage,0)
    return np.where(outer & hair & seed, corrected, alpha)


def recover_strands(source,old,alpha):
    """Estimate fractional coverage of dark hair against saturated blue."""
    import cv2
    import numpy as np
    h,w=alpha.shape
    chroma=old[2]-old[0]
    if chroma<105 or old[1]<=old[0]+45:
        return alpha
    y,x=np.ogrid[:h,:w]
    outside=(y<.70*h)&((y<.21*h)|(abs(x-w/2)>.165*w))
    r,g,b=source.transpose(2,0,1)
    # Raw backdrop remains blue through fine hair. Estimate its transmitted fraction.
    loss=1-(b-r)/chroma
    contrast=(old[2]-b)/(old[2]-36)
    strength=np.clip(.72*loss+.28*contrast,0,1)
    # Anchor strand candidates to local backdrop, retaining thin isolated arcs.
    radius=round(w*.014)
    near=cv2.dilate((strength<.1).astype('uint8'),np.ones((2*radius+1,)*2,'uint8'))>0
    gate=outside & near & (b>r-4) & (g<old[1]+6) & (r<115) & (contrast>.045)
    weak=gate & (strength>.105) & ((r>old[0]+10) | (strength>.23))
    n,ids,stats,_=cv2.connectedComponentsWithStats(weak.astype('uint8'),8)
    valid=(stats[:,4]>=7) & (np.bincount(ids.ravel(),weights=(strength>.25).ravel(),minlength=n)>=2)
    valid[0]=False
    soft=np.clip((strength-.095)/.18,0,1)
    soft=soft*soft*(3-2*soft)
    return np.maximum(alpha,np.where(valid[ids],soft*strength,0))


def export_raw(raw, folder, jid, factor, background):
    """Keep the native Qwen subject and apply the chosen backdrop at export size."""
    import numpy as np
    from pipelines.qwen_studio_background import separate_qwen_background, qwen_foreground
    raw = Path(raw)
    prefix = 'qwen_enhance_' + jid
    if raw != folder / (prefix + '_qwen_raw.png') or factor not in (1, 2, 4):
        raise ValueError('Unexpected Enhance output')
    transparent = background == 'transparent'
    if not transparent:
        color = tuple(map(int, background.split(',')))
        if len(color) != 3 or any(v < 0 or v > 255 for v in color):
            raise ValueError('Invalid background color')
    path = folder / (prefix + ('_transparent.png' if transparent else '_selected.png'))
    with Image.open(raw) as decoded:
        image = decoded.convert('RGB')
    source, old, matte, empty = separate_qwen_background(image)
    if matte.shape != (image.height, image.width) or not np.isfinite(matte).all():
        raise ValueError('Invalid Enhance mask')
    alpha = np.where(empty, 0, matte)
    if alpha.max() < 0.5 or alpha.min() > 0.02:
        raise ValueError('Could not separate the portrait background')
    size = (image.width * factor, image.height * factor)
    if transparent:
        mask = Image.fromarray(np.rint(alpha * 255).clip(0,255).astype('uint8'))
        if factor != 1:
            image = image.resize(size, Image.Resampling.LANCZOS)
            mask = mask.resize(size, Image.Resampling.LANCZOS)
        image.putalpha(mask)
    else:
        # Remove residual backdrop colour at hair edges before scaling.
        alpha = refine_hair_gaps(source, old, alpha)
        alpha = recover_strands(source, old, alpha)
        alpha = np.where(alpha <= 4/255, 0, np.where(alpha >= 254/255, 1, alpha))
        subject = qwen_foreground((source, old, alpha, alpha == 0), target_background=color)
        if factor != 1:
            subject = subject.resize(size, Image.Resampling.LANCZOS)
        image = Image.new('RGB', size, color)
        image.paste(subject, mask=subject.getchannel('A'))
    image.save(path, format='PNG', compress_level=1)
    return path


def render(jid, job, progress):
    import numpy as np
    from pipelines.qwen_studio_admission import require_studio_uniform_admission
    from pipelines.qwen_edit_pipeline import QwenEditPipeline
    from pipelines.phase2_planner import validate_studio_input_photo
    from pipelines.studio_light_review import StudioLightReview
    from pipelines.qwen_studio_background import _private_review_directory
    if not client_uniform.eligible(job):
        raise RuntimeError("Ineligible local portrait")
    meta = job['metadata']
    factor = meta['upscale_factor']
    if factor not in (1,2,4) or meta['steps']!=4:
        raise ValueError('Unsupported export')
    source = Path(job['input_path'])
    with Image.open(source) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
    if validate_studio_input_photo(np.asarray(image))['decision']!='ACCEPTED':
        raise ValueError('Portrait did not pass input checks')
    progress(8, 'Checking local model files…')
    require_studio_uniform_admission(parallel=True)
    batch = meta.get("batch", False)
    if not batch:
        from enhance_body import condition
        import logging
        progress(9, 'Checking shoulder alignment and clothing coverage…')
        image, preparation = condition(image)
        logging.getLogger(__name__).info('Local Enhance camera preparation %s', preparation)
    light = StudioLightReview(image).source
    prompt = portrait_prompt(light, batch=meta.get("batch", False))
    transparent = meta['background_color']=='transparent'
    if not batch and not transparent:
        prompt = backdrop_instruction(meta['background_color']) + prompt
    folder = _private_review_directory(jid, direct=True)
    result = QwenEditPipeline().qwen_edit_enhancer(
        image_input=image, prompt=prompt, job_id='qwen_enhance_'+jid,
        background_color='255,255,255' if transparent else meta['background_color'],
        width=672, height=880, max_generation_dimension=896, conditioning_max_dimension=512,
        max_sequence_length=512, steps=4, seed=42, true_cfg_scale=1.0,
        reference_images=None, preserve_source_clothing=True, normalize_decoded_background=False,
        studio_output_size=(600,800) if batch else (672,880), studio_transparent=batch and transparent, studio_artifact_directory=folder,
        studio_skip_review=True, studio_delight_50=batch, raw_enhance_75=not batch,
        portrait_vl=True, progress_callback=progress)
    if not batch:
        progress(96, 'Applying selected background…')
        return export_raw(result, folder, jid, factor, meta['background_color'])
    from skin_finish import finish_local
    if not transparent:
        finish_local(source, result)
        # Keep the original Bulk finishing path.
        try:
            from adaptive_delight import finish_adaptive
            finish_adaptive(source, result)
        except Exception:
            import logging
            logging.getLogger(__name__).exception('Adaptive finish skipped. Keeping saved RGB export.')
    if factor > 1:
        with Image.open(result) as im:
            scaled = im.resize((600*factor,800*factor), Image.Resampling.LANCZOS)
        scaled.save(result, format='PNG', dpi=(300,300), compress_level=1)
    return result

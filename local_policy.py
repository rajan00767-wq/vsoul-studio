import os,json,hashlib
from pathlib import Path
home=Path(__file__).resolve().parent
def verify_local():
    if Path.cwd()!=home or os.getenv('VSOUL_LOCAL_DESKTOP')!='1' or os.getenv('VSOUL_PUBLIC_RELEASE_ENABLED') or os.getenv('VSOUL_CLIENT_POST_REVIEW')!='0':
        raise RuntimeError('Local testing only')
    snap=json.loads((home/'local.json').read_bytes())
    for n,h in snap['sources'].items():
        if hashlib.sha256((home/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Local build changed')
    return {n:dict(sha256=h) for n,h in snap['assets'].items()}

from pathlib import Path
import os,sys,hashlib,json,tempfile,time,socket,subprocess,secrets,asyncio,io
home=Path(__file__).resolve().parent
os.chdir(home)
assert sys.flags.isolated and sys.flags.no_site
sys.path[:0]=[str(home),str(home.parent/'clearance/site'),str(home.parent/'rc3/addon')]
for k in list(os.environ):
    if k.startswith('VSOUL_'):del os.environ[k]
os.environ.update(CUDA_VISIBLE_DEVICES='0',USE_HUB_KERNELS='NO',HF_HOME=str(home/'offline'),HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1',VSOUL_LOCAL_DESKTOP='1',VSOUL_CLIENT_POST_REVIEW='0',VSOUL_QWEN_GPU_VAE='1',OPENCV_OPENCL_RUNTIME='disabled')
from local_policy import verify_local
assets=verify_local()
exe=home.parent/'rc2_full/broker/valkey-server.exe'
for n,h in json.loads((home/'config/desktop_valkey.json').read_bytes())['files'].items():
    if hashlib.sha256((exe.parent/n).read_bytes()).hexdigest()!=h:raise RuntimeError('Broker file changed')
host='127.0.0.1'
port=8715
url=f'http://{host}:{port}'
with socket.socket() as sock:
    sock.bind((host,port))
with socket.socket() as sock:
    sock.bind((host,0))
    bp=sock.getsockname()[1]
pw=secrets.token_hex(32)
os.environ['VSOUL_VALKEY_URL']=f'redis://:{pw}@{host}:{bp}/0'
import main,torch,redis,uvicorn,skin_finish
from fastapi import FastAPI,Request,File,Form,UploadFile,Response,HTTPException
from fastapi.responses import HTMLResponse
from api.uniform_submission import uniform_swap
from api.delivery_routes import get_job_status
from api.routes import download_result
from api import client_uniform
from pipelines.qwen_studio_admission import verified_delight_adapter
from PIL import Image
from uuid import UUID
assert torch.cuda.is_available() and client_uniform.enabled() and not os.getenv('VSOUL_PUBLIC_RELEASE_ENABLED')
assert verified_delight_adapter(4).name=='Studio-DeLight-50-Lightning4-BF16.safetensors'
assert main._js.REDIS_URL==os.environ['VSOUL_VALKEY_URL']
lab=FastAPI(docs_url=None,redoc_url=None,openapi_url=None,lifespan=main.lifespan)
@lab.middleware('http')
async def guard(req:Request,call_next):
    if not req.client or req.client.host!=host or req.headers.get('host')!=f'{host}:{port}' or req.headers.get('origin',url)!=url or req.headers.get('sec-fetch-site','none') not in ('none','same-origin'):
        return Response(status_code=403)
    if req.method=='POST':
        same_site = req.headers.get('sec-fetch-site')=='same-origin' and req.url.path.startswith('/api/')
        if req.headers.get('origin')!=url or (not same_site and req.headers.get('x-vsoul-local')!='1'):
            return Response(status_code=403)
        size=req.headers.get('content-length','0' if req.url.path.endswith('/cancel') else '')
        if not size.isdecimal() or int(size)>41*1024**2:return Response(status_code=413)
    r=await call_next(req)
    r.headers['Cache-Control']='no-store'
    r.headers['Content-Security-Policy']="default-src 'self'; img-src 'self' blob: data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    r.headers['X-Content-Type-Options']='nosniff'
    return r
@lab.get('/')
async def index():return HTMLResponse((home/'index.html').read_text(encoding='utf8'))
@lab.get('/health')
async def health():
    return dict(cpu_skin_finish=True,ready=main._js.health_check() and client_uniform.enabled(),studio_delight=.5,enhance_delight=.75,enhance_raw=True,enhance_skin_finish=False,private_review=False,local=True,public=False)
@lab.get('/api/health')
async def ui_health():
    ok=(await health())['ready']
    return dict(server_status='healthy' if ok else 'degraded',
                workflow_readiness=dict(uniform='ready' if ok else 'queue_unavailable',
                                        qwen_enhance='ready' if ok else 'queue_unavailable',
                                        bulk='ready' if ok else 'queue_unavailable',offline_enhance='disabled'))

from api.routes import cancel_job
from api.delivery_routes import create_zip,get_zip,download_zip
lab.post('/api/jobs/{job_id}/cancel')(cancel_job)
lab.post('/api/zip')(create_zip)
lab.get('/api/zip/{zip_id}')(get_zip)
lab.get('/api/zip/{zip_id}/download')(download_zip)
def valid_background(color):
    channels=color.split(',')
    return color=='transparent' or (len(channels)==3 and all(c.isascii() and c.isdigit() and len(c)<=3 and int(c)<=255 for c in channels))

async def check_upload(f,name):
    data=await f.read(20*1024**2+1)
    if len(data)>20*1024**2:raise HTTPException(413,'Maximum file size is 20 MB.')
    if hashlib.sha256(data).hexdigest()=='37cf2512a29cab36829643c57d47ffde5832bacc5d76f4d1021c366544e2c7c5':raise HTTPException(403,'This diagnostic image is excluded.')
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ('JPEG','PNG') or im.width*im.height>25000000:raise ValueError()
            f.filename=name+('.jpg' if im.format=='JPEG' else '.png')
            im.verify()
    except Exception:raise HTTPException(400,'Use a valid JPEG or PNG up to 25 megapixels.')
    await f.seek(0)

@lab.post('/api/qwen/enhance')
async def enhance(request:Request,response:Response,file:UploadFile=File(...),
                  background_color:str=Form('255,255,255'),upscale_factor:int=Form(1),
                  width:int=Form(600),height:int=Form(800),steps:int=Form(4),
                  priority:str=Form('normal')):
    if (width,height,steps)!=(600,800,4) or upscale_factor not in (1,2,4) or priority not in ('normal','bulk') or not valid_background(background_color):
        raise HTTPException(400,'Unsupported enhancement options.')
    import local_enhance
    filename=file.filename
    await check_upload(file,'photo')
    return await local_enhance.enqueue(request,response,file,filename,background_color,upscale_factor,priority)

@lab.post('/api/uniform')
async def submit(request:Request,response:Response,person_file:UploadFile=File(...),uniform_file:UploadFile=File(...),collar_type:str=Form('UNKNOWN'),bg_color:str=Form('224,224,224')):
    if collar_type not in ('UNKNOWN','MANDARIN') or not valid_background(bg_color):raise HTTPException(400,'Choose a supported background and collar.')
    await check_upload(person_file,'photo')
    await check_upload(uniform_file,'shirt')
    return await uniform_swap(person_file,uniform_file,bg_color=bg_color,engine='qwen-image-edit',generation_mode='quality',width=600,height=800,strategy=None,latent_lock=None,rgb_restoration=None,school_id_profile=None,collar_type=collar_type,request=request,response=response,priority='normal',seed=42)
@lab.get('/api/job/{job_id}')
async def poll(job_id:UUID,request:Request):
    j=await get_job_status(str(job_id),request)
    return {k:j.get(k) for k in ('status','progress','message','result_url','queue_position','stage','eta_seconds','original_filename')}
@lab.get('/api/download/{job_id}')
async def result(job_id:UUID,request:Request):
    return await download_result(str(job_id),request)
@lab.post('/stop')
async def stop():
    if main._js.queue_length() or active:return Response(status_code=409)
    server.should_exit=True
    return {'stopped':True}
active=False
execute=main._execute_queued_job
async def busy(*args,**kw):
    global active
    active=True
    try:return await execute(*args,**kw)
    finally:active=False
main._execute_queued_job=busy
with tempfile.TemporaryDirectory(dir=home) as td:
    Path(td,'local.conf').write_text(f'bind 127.0.0.1\nport {bp}\nprotected-mode yes\nrequirepass {pw}\nsave ""\nappendonly no\n')
    proc=subprocess.Popen([str(exe),'local.conf'],cwd=td,creationflags=subprocess.CREATE_NO_WINDOW,stdout=subprocess.DEVNULL,stderr=subprocess.STDOUT)
    try:
        r=redis.Redis.from_url(main._js.REDIS_URL,socket_timeout=1)
        for _ in range(80):
            if proc.poll() is not None:raise RuntimeError('Broker did not start')
            try:
                if r.ping():break
            except redis.ConnectionError:time.sleep(.1)
        assert r.dbsize()==0 and main._js.health_check()
        server=uvicorn.Server(uvicorn.Config(lab,host=host,port=port,proxy_headers=False,access_log=False,ws='none',http='h11',loop='asyncio'))
        server.run()
    finally:
        proc.terminate()
        proc.wait(timeout=10)

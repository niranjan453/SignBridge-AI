"""SpringBridge runtime, one serialized detector shared by independent sessions."""
import asyncio, tempfile, time, logging, os

def usage(event, started, cpu):
    if os.getenv("RENDER") == "true":
        import resource
        logging.getLogger("uvicorn.error").info(
            "%s wall=%.3fs CPU=%.3fs peakRSS=%.1fMiB",
            event, time.monotonic()-started, time.process_time()-cpu,
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
from collections import deque
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from fastapi import APIRouter, HTTPException, Request, WebSocket, WebSocketDisconnect
from starlette.concurrency import run_in_threadpool
from app.auth import DB, OptionalUser, user_from_token
from app.models import Translation
from app.schemas import Mode
from PIL import Image
import io

router=APIRouter()
ROOT=Path(__file__).resolve().parents[2]
MAX=100*1024**2

def load():
    (ROOT/"temp/uploads").mkdir(parents=True,exist_ok=True)
    from inference import Predictor
    started,cpu = time.monotonic(),time.process_time()
    model = Predictor()
    usage("startup",started,cpu)
    return model

def info(state):
    p=state.predictor
    return dict(ready=True,labels=p.c['labels']+['Hi / Hello','How are you?'],
        device=p.device,frames=p.c['frames'],threshold=p.c['threshold'],
        greeting_threshold=p.router.threshold,palm_threshold=p.router.palm_threshold,
        aliases={'Hello':['Hi','Hello']},model='SpringBridge AI')

@router.get('/vocabulary')
def vocabulary(request:Request):
    return info(request.app.state)

def record(db,user,result):
    if user and user.settings.save_history and result['text']:
        db.add(Translation(id=result['id'],user_id=user.id,mode='sign-to-text',
            output_text=result['text'],status='completed',model_version='SpringBridge-1+greetings',is_mock=False))
        db.commit()

async def predict(state,source,live=False):
    async with state.predict_lock:
        started,cpu = time.monotonic(),time.process_time()
        r=await run_in_threadpool(state.predictor.predict,source,live)
        usage("live" if live else "upload",started,cpu)
    r.pop('error',None)
    return dict(r,id=uuid4(),mode=Mode.SIGN_TO_TEXT,is_mock=False,model_name=r['model'],
        model_version='SpringBridge-1+greetings',timestamp=datetime.now(timezone.utc),
        output_text=r['text'],recognized_text=r['text'],input_type='frame' if live else 'video',
        processing_time_ms=r['inference_time_ms'])

@router.post('/translations/sign-to-text',openapi_extra={'requestBody':{'required':True,'content':{'video/mp4':{'schema':{'type':'string','format':'binary'}}}}})
async def upload(request:Request,db:DB,user:OptionalUser):
    state=request.app.state
    if not request.headers.get('content-type','').split(';')[0].startswith(('video/','application/octet-stream')):
        raise HTTPException(415,'Select a video file')
    if user:db.rollback()
    if state.uploads>=4:raise HTTPException(429,'Busy. Try again shortly.')
    state.uploads+=1
    try:
        with tempfile.TemporaryDirectory(dir=ROOT/'temp/uploads') as folder:
            path=Path(folder)/'clip.mp4'
            with path.open('wb') as f:
                async for block in request.stream():
                    if f.tell()+len(block)>MAX:raise HTTPException(413,'Video exceeds 100 MiB')
                    f.write(block)
            if not path.stat().st_size:raise HTTPException(400,'Empty video')
            result=await predict(state,path)
            if result['status']=='invalid_video':raise HTTPException(422,'Invalid or incomplete video')
            record(db,user,result)
            return result
    finally:
        state.uploads-=1
        if not state.uploads and os.getenv("RENDER")=="true":
            logging.getLogger("uvicorn.error").info("Cleanup temp_dirs=%d",len(list((ROOT/"temp/uploads").iterdir())))

@router.post('/translations/{mode}')
async def unsupported(mode:str):
    raise HTTPException(501,'This mode is not supported by the local recognition model.')

def jpeg(data):
    import cv2,numpy as np
    if not data or len(data)>512*1024:raise ValueError()
    with Image.open(io.BytesIO(data)) as im:
        if im.format!='JPEG' or max(im.size)>1280:raise ValueError()
    frame=cv2.imdecode(np.frombuffer(data,np.uint8),1)
    if frame is None:raise ValueError()
    return frame

@router.websocket('/ws/sign-recognition')
async def live(socket:WebSocket):
    state=socket.app.state
    if socket.headers.get('origin') not in [None,*state.settings.cors_origins] or len(state.sign_sessions)>=state.settings.ws_max_sessions:
        await socket.close(code=1008);return
    sid=uuid4();state.sign_sessions.add(sid)
    frames=deque(maxlen=24);last=previous='';token=None
    try:
        await socket.accept()
        start=await asyncio.wait_for(socket.receive_json(),15)
        if not isinstance(start,dict) or start.get('type')!='start':raise ValueError()
        token=start.get('token')
        if token:
            with state.sessions() as db:user_from_token(socket,db,token)
        await socket.send_json(dict(type='ready',session_id=str(sid),frames=24))
        while True:
            msg=await asyncio.wait_for(socket.receive(),60)
            if msg['type']=='websocket.disconnect':break
            if msg.get('text')=='stop':await socket.close();break
            if msg.get('text')=='clear':
                frames.clear();last=previous=''
                await socket.send_json({'type':'cleared'});continue
            data=msg.get('bytes')
            if not data or len(data)>524288:raise ValueError()
            frames.append(data)
            if len(frames)<24:continue
            batch=map(jpeg,tuple(frames))
            result=await predict(state,batch,True)
            del batch
            for _ in range(5):frames.popleft()
            w=result['text']
            confirmed=bool(w and (w==previous or (result.get('branch')=='greeting' and result['confidence']>=.97 and result['hand_coverage']>=.5)))
            previous=w
            if w and not confirmed:
                result.update(status='confirming',text='',output_text='',recognized_text='')
            result.update(type='prediction',accepted=confirmed and last!=w)
            if result['accepted']:
                last=w
                if token:
                    with state.sessions() as db:record(db,user_from_token(socket,db,token),result)
            from fastapi.encoders import jsonable_encoder
            await socket.send_json(jsonable_encoder(result))
    except WebSocketDisconnect:pass
    except (ValueError,HTTPException,asyncio.TimeoutError,OSError,KeyError):
        await socket.close(code=1008)
    finally:frames.clear();state.sign_sessions.discard(sid)

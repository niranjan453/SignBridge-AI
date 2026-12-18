from vision import *
from net import *
from greeting import Router
import time,threading,hashlib
import os
torch.set_num_threads(int(os.getenv("INFERENCE_THREADS", "3")))
class Predictor:
 def __init__(self,device=None):
  self.device=device or ('cuda' if torch.cuda.is_available() else 'cpu')
  if hashlib.sha256(Path('models/springbridge_final.pt').read_bytes()).hexdigest()!=Path('models/sha256.txt').read_text().strip():raise ValueError('Checkpoint integrity check failed')
  self.model,self.c=restore(self.device)
  self.router=Router(self.device);self.h=detector();self.lock=threading.Lock()
 def close(self):self.h.close()
 @torch.inference_mode()
 def predict(self,source,live=False):
  start=time.perf_counter()
  result=dict(model='SpringBridge AI',status='invalid_video',text='',confidence=None,device=self.device)
  try:
   with self.lock:
    p=observe(source,self.h) if live else decode(source,self.h)[0]
   x,q=encode(p,self.c['frames'])
   result.update(hand_coverage=q,preprocessing_ms=round((time.perf_counter()-start)*1000,2),frames=len(p))
   active=False
   for j in (7,28):
    a=p[:,j:j+21];a=a[a[:,0].any(1)]
    if len(a)>2 and np.linalg.norm(a-a.mean(0),axis=2).mean()>.012:active=True
   greeting,score=self.router.decide(x,p) if q>=.25 else ('',0.)
   # Live signing requires displacement or finger movement relative to the body.
   body=x[:,[0,1,2,3,5,6],:2]
   motion=float(np.linalg.norm(np.diff(body,axis=0),axis=2).max(axis=1).mean())
   if q<self.c['min_hand'] or (live and (not active or motion<.018)):result.update(status='insufficient_observation')
   elif greeting:
    aliases=['Hi','Hello'] if greeting=='Hello' else [greeting]
    result.update(status='recognized',text='Hi / Hello' if greeting=='Hello' else greeting,aliases=aliases,confidence=score,branch='greeting')
   else:
    ts=time.perf_counter()
    z=(torch.from_numpy(x)-self.c['mean'])/self.c['std']
    probs=self.model(z[None].to(self.device)).softmax(1)[0].cpu()
    v,i=probs.max(0);yes=float(v)>=self.c['threshold']
    result.update(status='recognized' if yes else 'unknown',text=self.c['labels'][int(i)] if yes else '',confidence=float(v),classifier_ms=round((time.perf_counter()-ts)*1000,3))
  except (cv2.error,ValueError,OSError,RuntimeError) as e:result.update(error=str(e)[:130])
  result['inference_time_ms']=round((time.perf_counter()-start)*1000,2)
  return result
_single=None
def predict_video(video_path):
 global _single
 if _single is None:_single=Predictor()
 return _single.predict(video_path)
if __name__=='__main__':
 import sys,json
 for p in sys.argv[1:]:print(json.dumps(predict_video(p)),flush=True)
 if _single:_single.close()

from pathlib import Path
import torch,hashlib,os
from palm import geometry
from net import Net
G=Path('greetings')
NAMES=['Other','Hello','How are you?']
class Router:
 def __init__(self,device):
  path=G/'router.pt'
  if hashlib.sha256(path.read_bytes()).hexdigest()!=(G/'sha256.txt').read_text().strip():raise ValueError('Router checkpoint integrity')
  c=torch.load(path,map_location='cpu',weights_only=True)
  pose=G/'pose.joblib'
  if hashlib.sha256(pose.read_bytes()).hexdigest()!=(G/'pose.sha256').read_text().strip():raise ValueError('Palm checkpoint integrity')
  if os.getenv('PALM_CACHE'):
   from freeze_palm import Forest
   self.palm=Forest(os.environ['PALM_CACHE'],hashlib.sha256(pose.read_bytes()).hexdigest())
   self.palm_threshold=self.palm.cutoff
  else:
   import joblib
   self.palm,self.palm_threshold=joblib.load(pose)
  self.ms=[];self.device=device;self.threshold=c['threshold']
  self.mean=c['mean'].to(device);self.std=c['std'].to(device)
  for state in c['states']:
   m=Net(3);m.load_state_dict(state);self.ms.append(m.eval().to(device))
 @torch.inference_mode()
 def scores(self,x):
  z=(torch.as_tensor(x,device=self.device)-self.mean)/self.std
  return torch.stack([m(z).softmax(1) for m in self.ms]).mean(0).cpu()
 def decide(self,x,p):
  prob=self.scores(x[None])[0];v,i=prob.max(0)
  if i and float(v)>=self.threshold:return NAMES[int(i)],float(v)
  support=float(self.palm.predict_proba([geometry(p)])[0,1])
  if support>=self.palm_threshold and prob[1]>prob[2]:return 'Hello',support
  return '',0.

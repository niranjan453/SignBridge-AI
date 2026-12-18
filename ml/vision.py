import cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(1)
def detector():
 import mediapipe as mp
 return mp.solutions.holistic.Holistic(model_complexity=0,smooth_landmarks=True)
def observe(frames,h):
 h.reset()
 def points(g,idx,minv=0):
  if g is None:return np.zeros((len(idx),2))
  return [[p.x,p.y] if p.visibility>=minv else [0,0] for p in (g.landmark[i] for i in idx)]
 out=[]
 for f in frames:
  scale=448/max(f.shape[:2])
  r=h.process(cv2.cvtColor(cv2.resize(f,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB))
  out.append(np.vstack([points(r.pose_landmarks,[11,12,13,14,15,16,0],.35),points(r.left_hand_landmarks,range(21)),points(r.right_hand_landmarks,range(21)),points(r.face_landmarks,[4,61,291])]))
 return np.array(out,np.float32)
def decode(path,h):
 c=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
 try:
  rot=c.get(cv2.CAP_PROP_ORIENTATION_META);c.set(cv2.CAP_PROP_ORIENTATION_AUTO,1)
  n=int(c.get(7));fps=c.get(5)
  if not c.isOpened() or not 8<=n<=1800 or not 1<=fps<=240 or c.get(3)*c.get(4)>9000000:raise ValueError('Invalid video or unsupported dimensions')
  ids=np.rint(np.linspace(0,n-1,min(n,24))).astype(int)
  def frames():
   for i in range(n):
    if not c.grab():raise ValueError('Incomplete video')
    if i in ids:
     ok,f=c.retrieve()
     if not ok:raise ValueError('Unreadable frame')
     yield f
  return observe(frames(),h),ids/fps,rot
 finally:c.release()
def encode(p,n):
 p=p[np.rint(np.linspace(0,len(p)-1,n)).astype(int)]
 m=p.any(2);w=np.linalg.norm(p[:,0]-p[:,1],axis=1)
 ok=m[:,0]&m[:,1]&(w>.035)
 body=(p-p[:,:2].mean(1,keepdims=True))/w.clip(.035)[:,None,None]
 body*= (m&ok[:,None])[:,:,None]
 local=[]
 for j in (7,28):
  a=p[:,j:j+21];s=np.linalg.norm(a[:,5]-a[:,17],axis=1)
  local.append((a-a[:,:1])/s.clip(.018)[:,None,None]*m[:,j:j+21,None])
 x=np.concatenate([body[:,[2,3,4,5,6,7,28,49,50,51]],*local],1).clip(-4,4)
 mask=np.concatenate([m[:,[2,3,4,5,6,7,28,49,50,51]]&ok[:,None],m[:,7:49]],1)
 d=np.zeros_like(x);d[1:]=np.diff(x,axis=0)*(mask[1:]&mask[:-1])[:,:,None]
 return np.concatenate([x,d.clip(-2,2),mask[:,:,None]],2).astype('f'),float((ok&(m[:,7]|m[:,28])).mean())

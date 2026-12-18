from vision import *
def geometry(p):
 # Compare each wrist to its own shoulder and encode the highest hand in the window.
 out=[]
 for j,side in [(7,0),(28,1)]:
  a=p[:,j:j+21];w=np.linalg.norm(p[:,0]-p[:,1],axis=1)
  ok=a[:,0].any(1)&p[:,0].any(1)&p[:,1].any(1)&(w>.035)
  if ok.sum()<4:continue
  a=a[ok];width=w[ok,None]
  wrist=(a[:,0]-p[ok,side])/width
  local=(a-a[:,:1])/np.linalg.norm(a[:,9]-a[:,0],axis=1).clip(.015)[:,None,None]
  tips=local[:,[4,8,12,16,20]]
  span=np.linalg.norm(tips[:,1:]-tips[:,:-1],axis=2)
  feats=np.c_[wrist,local[:,9],tips.reshape(len(a),-1),span,np.linalg.norm(tips,axis=2)]
  ids=np.argsort(wrist[:,1])[:max(4,len(a)//2)]
  f=feats[ids]
  out.append((float(f[:,1].mean()),np.r_[np.median(f,0),np.std(f,0),np.ptp(wrist,axis=0)]))
 return min(out,key=lambda a:a[0])[1] if out else np.zeros(48)

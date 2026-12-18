import torch
from torch import nn
class Net(nn.Module):
 def __init__(self,k):
  super().__init__()
  self.cnn=nn.Sequential(nn.Conv1d(5,32,3,padding=1),nn.BatchNorm1d(32),nn.GELU(),nn.Conv1d(32,48,3,padding=1),nn.BatchNorm1d(48),nn.GELU(),nn.AvgPool1d(2),nn.Flatten(),nn.Linear(48*26,128),nn.LayerNorm(128),nn.GELU(),nn.Dropout(.25))
  self.seq=nn.LSTM(128,80,batch_first=True,bidirectional=True)
  self.head=nn.Sequential(nn.LayerNorm(320),nn.Dropout(.35),nn.Linear(320,k))
 def forward(self,x):
  b,t=x.shape[:2]
  h=self.cnn(x.reshape(-1,52,5).transpose(1,2)).reshape(b,t,128)
  y,_=self.seq(h)
  return self.head(torch.cat([y.mean(1),y.amax(1)],1))
def restore(device):
 c=torch.load('models/springbridge_final.pt',map_location='cpu',weights_only=True)
 m=Net(len(c['labels']));m.load_state_dict(c['state'])
 return m.to(device).eval(),c

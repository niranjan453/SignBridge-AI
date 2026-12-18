from pathlib import Path
import cv2,numpy as np,pytest
from fastapi import WebSocketDisconnect
from test_backend import API,real_clip
WS=API+'/ws/sign-recognition'
def test_integrated(client,tmp_path,monkeypatch):
    monkeypatch.setattr("app.spring.ROOT", tmp_path)
    (tmp_path/"temp/uploads").mkdir(parents=True)
    info=client.get(API+'/vocabulary').json()
    assert len(info['labels'])==24 and info['device'] in {'cpu','cuda'}
    result=real_clip(client).json()
    assert result['text']=='Bird' and result['is_mock'] is False
    target=API+'/translations/sign-to-text'
    assert client.post(target,content=b'bad',headers={'Content-Type':'video/mp4'}).status_code==422
    assert client.post(target,content=b'bad',headers={'Content-Type':'text/plain'}).status_code==415
    p=tmp_path/'empty.avi';w=cv2.VideoWriter(str(p),cv2.VideoWriter_fourcc(*'MJPG'),12,(320,240))
    for _ in range(16):w.write(np.zeros((240,320,3),np.uint8))
    w.release()
    assert client.post(target,content=p.read_bytes(),headers={'Content-Type':'video/avi'}).json()['status']=='insufficient_observation'
    assert not list((tmp_path/'temp/uploads').iterdir())
def test_session_isolation(client):
    with client.websocket_connect(WS) as a,client.websocket_connect(WS) as b:
        for s in (a,b):s.send_json({'type':'start'})
        assert a.receive_json()['session_id']!=b.receive_json()['session_id']
        img=cv2.imencode('.jpg',np.zeros((220,260,3),np.uint8))[1].tobytes()
        for _ in range(23):a.send_bytes(img)
        b.send_bytes(img);b.send_text('clear')
        assert b.receive_json()['type']=='cleared'
        a.send_bytes(img);r=a.receive_json()
        assert r['status']=='insufficient_observation' and not r['accepted']
        a.send_text('stop');b.send_text('stop')
    assert not client.app.state.sign_sessions
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(WS,headers={'origin':'http://untrusted.invalid'}):pass
def test_invalid_socket_credentials(client):
    with client.websocket_connect(WS) as s:
        s.send_json({'type':'start','token':'invalid'})
        with pytest.raises(WebSocketDisconnect):s.receive_json()

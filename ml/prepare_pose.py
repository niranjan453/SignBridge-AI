"""Provision the verified MediaPipe lite asset in a writable virtual environment."""
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from urllib.request import urlopen

digest = '1150dc68a713b80660b90ef46ce4e85c1c781bb88b6e3512cc64e6a685ba5588'
path = Path(find_spec('mediapipe').origin).parent/'modules/pose_landmark/pose_landmark_lite.tflite'
if not path.exists():
    with urlopen('https://storage.googleapis.com/mediapipe-assets/'+path.name, timeout=120) as source:
        data = source.read()
    if sha256(data).hexdigest() != digest:
        raise ValueError('Unexpected MediaPipe download')
    path.write_bytes(data)
if sha256(path.read_bytes()).hexdigest() != digest:
    raise ValueError('Unexpected MediaPipe pose model')
print('MediaPipe lite asset verified')

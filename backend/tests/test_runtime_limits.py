"""Exercise the binary-frame and raw-upload protocols without private recordings."""
import pytest
from fastapi import WebSocketDisconnect

from app import spring
from test_backend import API


def test_upload_limits_and_cleanup(client, monkeypatch, tmp_path):
    monkeypatch.setattr(spring, "ROOT", tmp_path)
    monkeypatch.setattr(spring, "MAX", 64)
    folder = tmp_path / "temp/uploads"
    folder.mkdir(parents=True)
    url = API + "/translations/sign-to-text"
    headers = {"Content-Type": "video/mp4"}
    for body, expected in [(b"", 400), (bytes(65), 413), (b"bad", 422)]:
        assert client.post(url, headers=headers, content=body).status_code == expected
        assert not list(folder.iterdir())
        assert client.app.state.uploads == 0


def test_socket_rejects_invalid_frames_and_releases_sessions(client):
    for frame in [b"", bytes(524289)]:
        with client.websocket_connect(API + "/ws/sign-recognition") as socket:
            socket.send_json({"type": "start"})
            assert socket.receive_json()["type"] == "ready"
            socket.send_bytes(frame)
            with pytest.raises(WebSocketDisconnect) as closed:
                socket.receive_json()
            assert closed.value.code == 1008
        assert not client.app.state.sign_sessions


def test_no_simulated_translation(client):
    for mode in ("text-to-sign", "speech-to-text", "sign-to-speech"):
        response = client.post(API + "/translations/" + mode, json={"text": "Hello"})
        assert response.status_code == 501
        assert "output_text" not in response.json()

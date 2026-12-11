
"use client";

import { useEffect, useRef, useState } from "react";
import Shell from "@/components/Shell";

interface HistoryItem {
  id: string;
  type: "Sign → Text";
  result: string;
  time: string;
}

export default function SignToText() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  const [cameraActive, setCameraActive] = useState(false);
  const [recording, setRecording] = useState(false);
  const [recognized, setRecognized] = useState("—");
  const [confidence, setConfidence] = useState(0);
  const [capturedUrl, setCapturedUrl] = useState("");
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [saved, setSaved] = useState(false);

  // Stop camera and recording safely.
  const stopCamera = () => {
    if (
      recorderRef.current &&
      recorderRef.current.state !== "inactive"
    ) {
      recorderRef.current.stop();
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    recorderRef.current = null;
    setCameraActive(false);
    setRecording(false);
  };

  // Start camera and attach its stream to the video element.
  const startCamera = async () => {
    setError("");
    setMessage("");
    setSaved(false);

    if (!navigator.mediaDevices?.getUserMedia) {
      setError(
        "Camera access is unavailable. Please use a supported browser and HTTPS or localhost."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          facingMode: "user",
          width: { ideal: 1280 },
          height: { ideal: 720 },
        },
        audio: false,
      });

      streamRef.current = stream;

      // The video element is always mounted, so it exists here.
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      setCameraActive(true);

      // Start recording if MediaRecorder is supported.
      if (typeof MediaRecorder !== "undefined") {
        chunksRef.current = [];

        let options: MediaRecorderOptions = {};

        if (MediaRecorder.isTypeSupported("video/webm;codecs=vp9")) {
          options = { mimeType: "video/webm;codecs=vp9" };
        } else if (MediaRecorder.isTypeSupported("video/webm")) {
          options = { mimeType: "video/webm" };
        }

        const recorder = new MediaRecorder(stream, options);

        recorderRef.current = recorder;

        recorder.ondataavailable = (event) => {
          if (event.data.size > 0) {
            chunksRef.current.push(event.data);
          }
        };

        recorder.onstop = () => {
          if (chunksRef.current.length > 0) {
            const blob = new Blob(chunksRef.current, {
              type: recorder.mimeType || "video/webm",
            });

            const url = URL.createObjectURL(blob);

            setCapturedUrl((previous) => {
              if (previous) URL.revokeObjectURL(previous);
              return url;
            });

            setMessage("Video captured successfully. You can preview it below.");
          }
        };

        recorder.onerror = () => {
          setError("Video recording failed. Please try again.");
        };

        recorder.start(1000);
        setRecording(true);
      } else {
        setMessage(
          "Live camera is active, but video recording is not supported by this browser."
        );
      }
    } catch (err) {
      console.error("Camera error:", err);

      if (err instanceof Error && err.name === "NotAllowedError") {
        setError("Camera permission denied. Please allow camera access in your browser.");
      } else if (err instanceof Error && err.name === "NotFoundError") {
        setError("No camera was found on this device.");
      } else if (err instanceof Error && err.name === "NotReadableError") {
        setError("Camera is being used by another application. Close it and try again.");
      } else {
        setError("Unable to start the camera. Please check your camera settings.");
      }

      stopCamera();
    }
  };

  // Stop recording and camera.
  const stopCapture = () => {
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      recorderRef.current.stop();
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }

    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }

    recorderRef.current = null;
    setCameraActive(false);
    setRecording(false);
  };

  // Sample result for frontend demonstration only.
  const loadSampleResult = () => {
    if (cameraActive) {
      stopCapture();
    }

    setRecognized("HELLO");
    setConfidence(94);
    setSaved(false);
    setMessage("Sample recognition result loaded. This is not real AI recognition.");
    setError("");
  };

  const clearResult = () => {
    stopCamera();

    setRecognized("—");
    setConfidence(0);
    setError("");
    setMessage("");
    setSaved(false);

    setCapturedUrl((previous) => {
      if (previous) URL.revokeObjectURL(previous);
      return "";
    });
  };

  const replaySpeech = () => {
    if (recognized === "—") return;

    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();

      const speech = new SpeechSynthesisUtterance(recognized);
      speech.rate = 0.9;
      speech.pitch = 1;

      window.speechSynthesis.speak(speech);
    }
  };

  const saveSession = () => {
    if (recognized === "—") return;

    let history: HistoryItem[] = [];

    try {
      const existing = localStorage.getItem("signbridge-history");
      if (existing) {
        history = JSON.parse(existing) as HistoryItem[];
      }
    } catch {
      history = [];
    }

    const newSession: HistoryItem = {
      id: `${Date.now()}`,
      type: "Sign → Text",
      result: recognized,
      time: new Date().toLocaleString("en-IN", {
        day: "2-digit",
        month: "short",
        hour: "2-digit",
        minute: "2-digit",
      }),
    };

    localStorage.setItem(
      "signbridge-history",
      JSON.stringify([newSession, ...history])
    );

    setSaved(true);
  };

  // Release camera and recorded video resources on unmount.
  useEffect(() => {
    return () => {
      if (recorderRef.current?.state !== "inactive") {
        recorderRef.current?.stop();
      }

      streamRef.current?.getTracks().forEach((track) => track.stop());

      if (capturedUrl) {
        URL.revokeObjectURL(capturedUrl);
      }
    };
  }, [capturedUrl]);

  return (
    <Shell title="Sign to Text">
      <div className="page">
        <div className="eyebrow">Recognition</div>

        <h1 className="page-title">Sign to Text / Speech</h1>

        <p className="page-subtitle">
          Capture a sign sequence and preview the recorded video.
        </p>

        <div className="grid grid-2" style={{ marginTop: 26 }}>
          {/* Camera and recording */}
          <div>
            <div className="camera-box">
              <div
                style={{
                  position: "relative",
                  width: "100%",
                  minHeight: 330,
                  background: "#111722",
                  borderRadius: 16,
                  overflow: "hidden",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                }}
              >
                <video
                  ref={videoRef}
                  autoPlay
                  playsInline
                  muted
                  style={{
                    display: cameraActive ? "block" : "none",
                    width: "100%",
                    height: "100%",
                    minHeight: 330,
                    objectFit: "cover",
                  }}
                />

                {!cameraActive && (
                  <div className="camera-placeholder">
                    <div className="camera-symbol">◉</div>

                    <div style={{ fontWeight: 650 }}>
                      Camera preview
                    </div>

                    <div style={{ fontSize: 12, marginTop: 6 }}>
                      Start the camera to begin recording
                    </div>
                  </div>
                )}

                {cameraActive && (
                  <>
                    <div
                      style={{
                        position: "absolute",
                        top: 16,
                        left: 16,
                        background: "rgba(0,0,0,0.65)",
                        color: "#fff",
                        padding: "7px 11px",
                        borderRadius: 20,
                        fontSize: 12,
                      }}
                    >
                      Camera active
                    </div>

                    {recording && (
                      <div
                        style={{
                          position: "absolute",
                          top: 16,
                          right: 16,
                          background: "#b42318",
                          color: "#fff",
                          padding: "7px 11px",
                          borderRadius: 20,
                          fontSize: 12,
                        }}
                      >
                        ● Recording
                      </div>
                    )}
                  </>
                )}
              </div>

              <div className="camera-controls">
                <button
                  className="btn btn-primary"
                  onClick={cameraActive ? stopCapture : startCamera}
                >
                  {cameraActive ? "Stop capture" : "Start capture"}
                </button>

                <button className="btn btn-secondary" onClick={clearResult}>
                  Clear
                </button>
              </div>
            </div>

            {error && (
              <div
                style={{
                  marginTop: 12,
                  padding: 12,
                  borderRadius: 10,
                  background: "#fff1f1",
                  color: "#b42318",
                  fontSize: 12,
                }}
              >
                {error}
              </div>
            )}

            {message && (
              <div
                style={{
                  marginTop: 12,
                  padding: 12,
                  borderRadius: 10,
                  background: "#eef8f2",
                  color: "#28734e",
                  fontSize: 12,
                }}
              >
                {message}
              </div>
            )}

            {capturedUrl && (
              <div className="card" style={{ marginTop: 18 }}>
                <strong style={{ fontSize: 14 }}>Recorded video preview</strong>

                <video
                  src={capturedUrl}
                  controls
                  playsInline
                  style={{
                    width: "100%",
                    marginTop: 12,
                    borderRadius: 10,
                    background: "#111722",
                  }}
                />

                <a
                  href={capturedUrl}
                  download="signbridge-capture.webm"
                  className="btn btn-secondary"
                  style={{ marginTop: 12 }}
                >
                  Download recording
                </a>
              </div>
            )}
          </div>

          {/* Recognition result */}
          <div className="card result-panel">
            <span className="status">
              <span className="dot" />

              {recording
                ? "Recording"
                : cameraActive
                ? "Camera active"
                : "Ready"}
            </span>

            <div className="muted" style={{ fontSize: 12, marginTop: 26 }}>
              Recognized sign
            </div>

            <div className="result-word">{recognized}</div>

            <div className="muted" style={{ fontSize: 12 }}>
              Sample confidence
            </div>

            <div className="confidence">
              <div style={{ width: `${confidence}%` }} />
            </div>

            <div
              style={{
                display: "flex",
                gap: 10,
                marginTop: 20,
                flexWrap: "wrap",
              }}
            >
              <button
                className="btn btn-primary"
                onClick={replaySpeech}
                disabled={recognized === "—"}
              >
                🔊 Replay speech
              </button>

              <button
                className="btn btn-secondary"
                onClick={saveSession}
                disabled={recognized === "—" || saved}
              >
                {saved ? "✓ Session saved" : "Save session"}
              </button>
            </div>

            <button
              className="btn btn-secondary"
              onClick={loadSampleResult}
              style={{ marginTop: 14 }}
            >
              Load sample recognition
            </button>

            <div
              className="card"
              style={{
                background: "#f8f9fc",
                marginTop: 22,
                padding: 15,
              }}
            >
              <strong style={{ fontSize: 13 }}>
                Frontend demonstration
              </strong>

              <p
                className="muted"
                style={{
                  fontSize: 12,
                  lineHeight: 1.6,
                  margin: "5px 0 0",
                }}
              >
                Live camera preview and video recording are handled by the
                browser. Recognition currently uses sample data. Actual ISL
                recognition and confidence scores will be provided by the
                AI recognition API.
              </p>
            </div>
          </div>
        </div>
      </div>
    </Shell>
  );
}

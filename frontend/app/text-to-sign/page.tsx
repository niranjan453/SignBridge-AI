
"use client";

import { useRef, useState } from "react";
import Shell from "@/components/Shell";

interface SpeechRecognitionResultItem {
  transcript: string;
}

interface SpeechRecognitionResult {
  [index: number]: SpeechRecognitionResultItem;
}

interface SpeechRecognitionResults {
  [index: number]: SpeechRecognitionResult;
}

interface SpeechRecognitionEvent extends Event {
  results: SpeechRecognitionResults;
}

interface SpeechRecognitionInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onstart: (() => void) | null;
  onresult: ((event: SpeechRecognitionEvent) => void) | null;
  onerror: ((event: Event) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

interface SpeechRecognitionConstructor {
  new (): SpeechRecognitionInstance;
}

interface SpeechRecognitionWindow extends Window {
  SpeechRecognition?: SpeechRecognitionConstructor;
  webkitSpeechRecognition?: SpeechRecognitionConstructor;
}

interface HistoryItem {
  id: string;
  type: "Text → Sign";
  result: string;
  time: string;
}

interface SignSequenceItem {
  word: string;
  videoUrl: string | null;
}

export default function TextToSign() {
  const [text, setText] = useState("");
  const [output, setOutput] = useState("");
  const [sequence, setSequence] = useState<SignSequenceItem[]>([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [translating, setTranslating] = useState(false);
  const [listening, setListening] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");

  const recognitionRef = useRef<SpeechRecognitionInstance | null>(null);

  const videoRef = useRef<HTMLVideoElement | null>(null);

  // Sample frontend sequence preparation.
  // Real ISL word mapping and video URLs will come from the API.
  const prepareDemoSequence = (sentence: string): SignSequenceItem[] => {
    const words = sentence
      .trim()
      .replace(/[.,!?;:]/g, "")
      .split(/\s+/)
      .filter(Boolean);

    return words.map((word) => ({
      word,
      videoUrl: null,
    }));
  };

  const translateToSign = () => {
    if (!text.trim()) {
      setError("Please enter a message first.");
      return;
    }

    setError("");
    setMessage("");
    setTranslating(true);
    setOutput("");
    setSequence([]);
    setCurrentIndex(0);
    setSaved(false);

    // Simulated frontend processing.
    // Replace this section with the real translation API later.
    setTimeout(() => {
      const cleanText = text.trim();
      const demoSequence = prepareDemoSequence(cleanText);

      setOutput(cleanText);
      setSequence(demoSequence);
      setCurrentIndex(0);
      setTranslating(false);

      setMessage(
        "Sequence prepared in demo mode. Actual ISL signs require sign-video assets or the translation API."
      );
    }, 800);
  };

  const startVoiceInput = () => {
    setError("");
    setMessage("");

    const speechWindow = window as SpeechRecognitionWindow;

    const SpeechRecognition =
      speechWindow.SpeechRecognition ||
      speechWindow.webkitSpeechRecognition;

    if (!SpeechRecognition) {
      setError(
        "Voice input is not supported in this browser. Please use Google Chrome."
      );
      return;
    }

    try {
      const recognition = new SpeechRecognition();

      recognitionRef.current = recognition;
      recognition.lang = "en-US";
      recognition.continuous = false;
      recognition.interimResults = false;

      recognition.onstart = () => {
        setListening(true);
      };

      recognition.onresult = (event: SpeechRecognitionEvent) => {
        const spokenText = event.results[0][0].transcript;

        setText(spokenText);
        setOutput("");
        setSequence([]);
        setSaved(false);
        setMessage("Speech converted to text. Click Translate to Sign.");
        setError("");
      };

      recognition.onerror = () => {
        setError(
          "Unable to recognize speech. Check microphone permission and try again."
        );
        setListening(false);
      };

      recognition.onend = () => {
        setListening(false);
      };

      recognition.start();
    } catch {
      setListening(false);
      setError("Could not start voice recognition. Please try again.");
    }
  };

  const stopVoiceInput = () => {
    recognitionRef.current?.stop();
    setListening(false);
  };

  const clearAll = () => {
    recognitionRef.current?.stop();

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }

    setText("");
    setOutput("");
    setSequence([]);
    setCurrentIndex(0);
    setTranslating(false);
    setListening(false);
    setSaved(false);
    setError("");
    setMessage("");
  };

  const playText = () => {
    if (!output) return;

    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();

      const speech = new SpeechSynthesisUtterance(output);
      speech.rate = 0.9;
      speech.pitch = 1;

      window.speechSynthesis.speak(speech);
    }
  };

  const selectSign = (index: number) => {
    setCurrentIndex(index);

    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }
  };

  const playCurrentSign = () => {
    const current = sequence[currentIndex];

    if (!current?.videoUrl) {
      setMessage(
        "No sign video is available for this word in the frontend demo."
      );
      return;
    }

    videoRef.current?.play().catch(() => {
      setError("Unable to play the sign video.");
    });
  };

  const playNextSign = () => {
    if (currentIndex < sequence.length - 1) {
      selectSign(currentIndex + 1);
    }
  };

  const playPreviousSign = () => {
    if (currentIndex > 0) {
      selectSign(currentIndex - 1);
    }
  };

  const saveSession = () => {
    if (!output) return;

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
      type: "Text → Sign",
      result: output,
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

  const currentSign = sequence[currentIndex];

  return (
    <Shell title="Text to Sign">
      <div className="page">
        <div className="eyebrow">Reverse translation</div>

        <h1 className="page-title">Text / Speech to Sign</h1>

        <p className="page-subtitle">
          Enter a message or use voice input to prepare a visual sign sequence.
        </p>

        <div className="grid grid-2" style={{ marginTop: 26 }}>
          {/* INPUT SECTION */}
          <div className="card">
            <h3 style={{ margin: 0 }}>Your message</h3>

            <p className="muted" style={{ fontSize: 12, marginTop: 6 }}>
              Type a sentence or use microphone input.
            </p>

            <label
              className="label"
              style={{ marginTop: 25 }}
              htmlFor="sign-message"
            >
              Enter text
            </label>

            <textarea
              id="sign-message"
              className="textarea"
              value={text}
              onChange={(event) => {
                setText(event.target.value);
                setSaved(false);
              }}
              placeholder="Type something like: Hello, how are you?"
              rows={7}
            />

            <div
              style={{
                display: "flex",
                gap: 10,
                marginTop: 16,
                flexWrap: "wrap",
              }}
            >
              <button
                className="btn btn-primary"
                onClick={translateToSign}
                disabled={!text.trim() || translating || listening}
              >
                {translating ? "Preparing..." : "Translate to Sign"}
              </button>

              <button
                className="btn btn-secondary"
                onClick={listening ? stopVoiceInput : startVoiceInput}
                disabled={translating}
              >
                {listening ? "Stop listening" : "🎙 Voice input"}
              </button>

              <button className="btn btn-secondary" onClick={clearAll}>
                Clear
              </button>
            </div>

            {listening && (
              <div
                style={{
                  marginTop: 15,
                  padding: 12,
                  borderRadius: 10,
                  background: "#eef3ff",
                  color: "#29427a",
                  fontSize: 12,
                }}
              >
                🎙 Listening... Speak clearly into your microphone.
              </div>
            )}

            {error && (
              <div
                style={{
                  marginTop: 15,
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
                  marginTop: 15,
                  padding: 12,
                  borderRadius: 10,
                  background: "#eef8f2",
                  color: "#28734e",
                  fontSize: 12,
                  lineHeight: 1.5,
                }}
              >
                {message}
              </div>
            )}
          </div>

          {/* SIGN OUTPUT SECTION */}
          <div className="card">
            <span className="status">
              <span className="dot" />
              {translating
                ? "Preparing sequence"
                : sequence.length
                ? "Sequence ready"
                : "Waiting for input"}
            </span>

            <div
              style={{
                marginTop: 18,
                background: "#111722",
                borderRadius: 16,
                minHeight: 290,
                padding: 18,
                display: "flex",
                flexDirection: "column",
                alignItems: "center",
                justifyContent: "center",
                color: "#fff",
                textAlign: "center",
              }}
            >
              {translating ? (
                <>
                  <div style={{ fontSize: 30, marginBottom: 12 }}>◌</div>
                  <strong>Preparing sign sequence</strong>
                  <div
                    style={{
                      fontSize: 12,
                      color: "#aab2c2",
                      marginTop: 7,
                    }}
                  >
                    Processing your message...
                  </div>
                </>
              ) : currentSign ? (
                <>
                  <div style={{ fontSize: 12, color: "#aab2c2" }}>
                    CURRENT SEQUENCE ITEM
                  </div>

                  <div
                    style={{
                      fontSize: 30,
                      fontWeight: 750,
                      marginTop: 12,
                      overflowWrap: "anywhere",
                    }}
                  >
                    {currentSign.word}
                  </div>

                  {currentSign.videoUrl ? (
                    <video
                      ref={videoRef}
                      src={currentSign.videoUrl}
                      controls
                      playsInline
                      style={{
                        width: "100%",
                        maxHeight: 230,
                        marginTop: 16,
                        borderRadius: 10,
                      }}
                    />
                  ) : (
                    <div
                      style={{
                        marginTop: 18,
                        padding: 18,
                        width: "100%",
                        border: "1px dashed #657084",
                        borderRadius: 12,
                        color: "#c3cad6",
                      }}
                    >
                      <div style={{ fontSize: 26, marginBottom: 10 }}>
                        <span aria-hidden="true">▣</span>
                      </div>

                      <strong style={{ fontSize: 13 }}>
                        Sign video not available
                      </strong>

                      <p
                        style={{
                          fontSize: 12,
                          lineHeight: 1.5,
                          color: "#aab2c2",
                          margin: "8px 0 0",
                        }}
                      >
                        The sign-video asset or AI translation response will
                        appear here when connected.
                      </p>
                    </div>
                  )}

                  <div
                    style={{
                      fontSize: 12,
                      color: "#aab2c2",
                      marginTop: 14,
                    }}
                  >
                    Item {currentIndex + 1} of {sequence.length}
                  </div>
                </>
              ) : (
                <>
                  <div style={{ fontSize: 34, marginBottom: 12 }}>▣</div>
                  <strong>Sign video player</strong>
                  <div
                    style={{
                      fontSize: 12,
                      color: "#aab2c2",
                      marginTop: 7,
                    }}
                  >
                    Your sign sequence will appear here.
                  </div>
                </>
              )}
            </div>

            {sequence.length > 0 && (
              <>
                <div
                  style={{
                    display: "flex",
                    gap: 8,
                    justifyContent: "space-between",
                    marginTop: 16,
                    flexWrap: "wrap",
                  }}
                >
                  <button
                    className="btn btn-secondary"
                    onClick={playPreviousSign}
                    disabled={currentIndex === 0}
                  >
                    ← Previous
                  </button>

                  <button
                    className="btn btn-primary"
                    onClick={playCurrentSign}
                    disabled={!currentSign?.videoUrl}
                  >
                    ▶ Play sign
                  </button>

                  <button
                    className="btn btn-secondary"
                    onClick={playNextSign}
                    disabled={currentIndex === sequence.length - 1}
                  >
                    Next →
                  </button>
                </div>

                <div style={{ marginTop: 20 }}>
                  <strong style={{ fontSize: 13 }}>
                    Prepared sequence
                  </strong>

                  <div
                    style={{
                      display: "flex",
                      flexWrap: "wrap",
                      gap: 8,
                      marginTop: 12,
                    }}
                  >
                    {sequence.map((item, index) => (
                      <button
                        key={`${item.word}-${index}`}
                        onClick={() => selectSign(index)}
                        style={{
                          padding: "9px 12px",
                          borderRadius: 9,
                          border:
                            currentIndex === index
                              ? "1px solid #263b70"
                              : "1px solid #e6e9ef",
                          background:
                            currentIndex === index ? "#eef2fa" : "#fff",
                          color: "#172033",
                          cursor: "pointer",
                          fontSize: 12,
                          fontWeight: 600,
                        }}
                      >
                        {index + 1}. {item.word}
                      </button>
                    ))}
                  </div>
                </div>
              </>
            )}

            {/* OUTPUT TEXT */}
            <div style={{ marginTop: 20 }}>
              <div className="muted" style={{ fontSize: 12 }}>
                Original message
              </div>

              <div
                style={{
                  marginTop: 6,
                  fontSize: 14,
                  fontWeight: output ? 600 : 400,
                  color: output ? "#172033" : "#8a92a1",
                  overflowWrap: "anywhere",
                }}
              >
                {output || "No translation yet"}
              </div>
            </div>

            {output && (
              <div
                style={{
                  display: "flex",
                  gap: 10,
                  marginTop: 18,
                  flexWrap: "wrap",
                }}
              >
                <button className="btn btn-primary" onClick={playText}>
                  🔊 Play text
                </button>

                <button
                  className="btn btn-secondary"
                  onClick={saveSession}
                  disabled={saved}
                >
                  {saved ? "✓ Session saved" : "Save session"}
                </button>

                <button className="btn btn-secondary" onClick={clearAll}>
                  New translation
                </button>
              </div>
            )}
          </div>
        </div>

        {/* INFORMATION */}
        <div
          className="card"
          style={{ marginTop: 18, background: "#f8f9fc" }}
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
            Text entry, speech input, sequence navigation and the video
            player interface are frontend features. The current sequence
            contains text tokens only, not actual ISL signs. Real sign
            translation requires linguistically correct ISL mapping and
            sign-video assets or an AI translation API.
          </p>
        </div>
      </div>
    </Shell>
  );
}

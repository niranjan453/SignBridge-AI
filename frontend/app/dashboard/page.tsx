
"use client";

import Link from "next/link";
import Shell from "@/components/Shell";
import { useEffect, useState } from "react";

interface HistoryItem {
  id: string;
  type: "Sign → Text" | "Text → Sign";
  result: string;
  time: string;
}

export default function Dashboard() {
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [userName, setUserName] = useState("Ayush");

  // Load history and profile from localStorage
  /* eslint-disable react-hooks/set-state-in-effect */
  useEffect(() => {
    const savedHistory = localStorage.getItem("signbridge-history");
    const savedProfile = localStorage.getItem("signbridge-profile");

    if (savedHistory) {
      try {
        const parsed = JSON.parse(savedHistory);

        if (Array.isArray(parsed)) {
          setHistory(parsed);
        }
      } catch {
        console.log("Unable to load dashboard history");
      }
    }

    if (savedProfile) {
      try {
        const profile = JSON.parse(savedProfile);

        if (profile.name) {
          setUserName(profile.name.split(" ")[0]);
        }
      } catch {
        console.log("Unable to load user profile");
      }
    }
  }, []);
  /* eslint-enable react-hooks/set-state-in-effect */

  const signToTextCount = history.filter(
    (item) => item.type === "Sign → Text"
  ).length;

  const textToSignCount = history.filter(
    (item) => item.type === "Text → Sign"
  ).length;

  const recentHistory = history.slice(0, 5);

  const hour = new Date().getHours();

  const greeting =
    hour < 12
      ? "Good morning"
      : hour < 17
      ? "Good afternoon"
      : "Good evening";

  return (
    <Shell title="Dashboard">
      <div className="page">
        <div className="eyebrow">Workspace</div>

        <h1 className="page-title">
          {greeting}, {userName}
        </h1>

        <p className="page-subtitle">
          Choose how you want to communicate. Your recent
          activity will appear here.
        </p>

        {/* Statistics */}
        <div
          className="grid grid-3"
          style={{ marginTop: 26 }}
        >
          <div className="card stat">
            <div>
              <div className="stat-label">
                Total translations
              </div>

              <div className="stat-value">
                {history.length}
              </div>
            </div>

            <div className="stat-icon">↔</div>
          </div>

          <div className="card stat">
            <div>
              <div className="stat-label">
                Sign → Text
              </div>

              <div className="stat-value">
                {signToTextCount}
              </div>
            </div>

            <div className="stat-icon">◉</div>
          </div>

          <div className="card stat">
            <div>
              <div className="stat-label">
                Text → Sign
              </div>

              <div className="stat-value">
                {textToSignCount}
              </div>
            </div>

            <div className="stat-icon">Aa</div>
          </div>
        </div>

        {/* Translation Options */}
        <div
          className="grid grid-2"
          style={{ marginTop: 20 }}
        >
          <Link
            href="/sign-to-text"
            className="feature"
          >
            <div>
              <div className="feature-icon">◉</div>

              <h3>Sign → Text / Speech</h3>

              <p>
                Use your camera to capture a sign sequence
                and view the recognized result.
              </p>
            </div>

            <div className="feature-footer">
              <span>Start camera</span>
              <span className="arrow">→</span>
            </div>
          </Link>

          <Link
            href="/text-to-sign"
            className="feature light"
          >
            <div>
              <div className="feature-icon">Aa</div>

              <h3>Text / Speech → Sign</h3>

              <p>
                Enter a message and view the returned
                visual sign output.
              </p>
            </div>

            <div className="feature-footer">
              <span>Start translation</span>
              <span className="arrow">→</span>
            </div>
          </Link>
        </div>

        {/* Recent Translations */}
        <div
          className="card"
          style={{ marginTop: 20 }}
        >
          <div
            style={{
              display: "flex",
              justifyContent: "space-between",
              alignItems: "center",
              marginBottom: 10,
              gap: 10,
              flexWrap: "wrap",
            }}
          >
            <div>
              <h2 className="card-title">
                Recent translations
              </h2>

              <p
                className="muted"
                style={{ fontSize: 12, marginTop: 5 }}
              >
                Your latest communication sessions
              </p>
            </div>

            <Link
              href="/history"
              className="btn btn-secondary"
            >
              View history
            </Link>
          </div>

          {recentHistory.length > 0 ? (
            recentHistory.map((item) => (
              <div
                className="history-row"
                key={item.id}
              >
                <div className="history-main">
                  <div className="history-badge">
                    {item.type === "Sign → Text" ? "S" : "T"}
                  </div>

                  <div>
                    <strong style={{ fontSize: 14 }}>
                      {item.result}
                    </strong>

                    <div
                      className="muted"
                      style={{ fontSize: 12 }}
                    >
                      {item.type}
                    </div>
                  </div>
                </div>

                <span
                  className="muted"
                  style={{ fontSize: 12 }}
                >
                  {item.time}
                </span>
              </div>
            ))
          ) : (
            <div
              style={{
                padding: "35px 15px",
                textAlign: "center",
              }}
            >
              <div style={{ fontSize: 30 }}>◷</div>

              <h3
                style={{
                  fontSize: 15,
                  fontWeight: 600,
                  marginTop: 10,
                }}
              >
                No translations yet
              </h3>

              <p
                className="muted"
                style={{
                  fontSize: 12,
                  marginTop: 6,
                }}
              >
                Start your first translation to see
                your activity here.
              </p>
            </div>
          )}
        </div>

        {/* Service Information */}
        <div
          className="card"
          style={{ marginTop: 20 }}
        >
          <div
            style={{
              display: "flex",
              alignItems: "center",
              justifyContent: "space-between",
              gap: 12,
            }}
          >
            <div>
              <h2 className="card-title">
                Service status
              </h2>

              <p
                className="muted"
                style={{ fontSize: 12, marginTop: 5 }}
              >
                Frontend demonstration mode
              </p>
            </div>

            <span
              style={{
                color: "#15803d",
                background: "#dcfce7",
                padding: "7px 12px",
                borderRadius: 20,
                fontSize: 12,
                fontWeight: 600,
              }}
            >
              ● Ready
            </span>
          </div>
        </div>
      </div>
    </Shell>
  );
}

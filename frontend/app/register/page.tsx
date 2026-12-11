"use client";

import Link from "next/link";
import { FormEvent, useState } from "react";
import { useRouter } from "next/navigation";

export default function Register() {
  const router = useRouter();

  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");

  const handleRegister = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setError("");

    // Name validation
    if (!name.trim()) {
      setError("Please enter your full name.");
      return;
    }

    // Email validation
    const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

    if (!email.trim()) {
      setError("Please enter your email address.");
      return;
    }

    if (!emailPattern.test(email)) {
      setError("Please enter a valid email address.");
      return;
    }

    // Password validation
    if (!password) {
      setError("Please create a password.");
      return;
    }

    if (password.length < 6) {
      setError("Password must be at least 6 characters.");
      return;
    }

    // Frontend demo registration
    localStorage.setItem(
      "signbridge-user",
      JSON.stringify({
        name: name.trim(),
        email: email.trim(),
      })
    );

    router.push("/dashboard");
  };

  return (
    <main className="auth-page">
      <section className="auth-left">
        <div>
          <Link href="/" className="brand">
            <div className="brand-mark">S</div>

            <div>
              <div className="brand-name">SignBridge</div>

              <div
                className="brand-sub"
                style={{ color: "#c8d0e1" }}
              >
                AI Communication
              </div>
            </div>
          </Link>

          <h1>A more accessible way to connect.</h1>

          <p>
            Create an account and keep your communication sessions
            organized in one place.
          </p>
        </div>
      </section>

      <section className="auth-right">
        <div className="auth-card">
          <div className="eyebrow">Get started</div>

          <h2>Create account</h2>

          <p className="small">
            Set up your SignBridge profile.
          </p>

          <form onSubmit={handleRegister}>
            {/* Full name */}
            <div className="field">
              <label className="label">
                Full name
              </label>

              <input
                className="input"
                type="text"
                placeholder="Your name"
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </div>

            {/* Email */}
            <div className="field">
              <label className="label">
                Email
              </label>

              <input
                className="input"
                type="email"
                placeholder="you@example.com"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
              />
            </div>

            {/* Password */}
            <div className="field">
              <label className="label">
                Password
              </label>

              <input
                className="input"
                type="password"
                placeholder="Create a password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
              />
            </div>

            {/* Error message */}
            {error && (
              <div
                style={{
                  marginTop: "12px",
                  marginBottom: "12px",
                  padding: "10px 12px",
                  borderRadius: "8px",
                  background: "#fef2f2",
                  border: "1px solid #fecaca",
                  color: "#dc2626",
                  fontSize: "14px",
                }}
              >
                {error}
              </div>
            )}

            {/* Create account */}
            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: "100%" }}
            >
              Create account
            </button>
          </form>

          <div className="auth-foot">
            Already have an account?{" "}
            <Link
              href="/login"
              style={{
                color: "var(--navy)",
                fontWeight: 700,
              }}
            >
              Sign in
            </Link>
          </div>
        </div>
      </section>
    </main>
  );
}
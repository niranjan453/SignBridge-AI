
"use client";
import {request,token} from "@/components/api";

import Shell from "@/components/Shell";
import { useEffect, useState } from "react";

export default function Profile() {
  const [name, setName] = useState("Guest");
  const [email, setEmail] = useState("");

  const [editMode, setEditMode] = useState(false);
  const [saved, setSaved] = useState(false);
  const [error, setError] = useState("");

  const [originalName, setOriginalName] = useState("Guest");
  const [originalEmail, setOriginalEmail] = useState("");

  // Load saved profile information
  /* eslint-disable react-hooks/set-state-in-effect */
  useEffect(() => {
    const savedProfile = localStorage.getItem("signbridge-profile");

    if (savedProfile) {
      try {
        const profile = JSON.parse(savedProfile);

        if (profile.name) {
          setName(profile.name);
          setOriginalName(profile.name);
        }

        if (profile.email) {
          setEmail(profile.email);
          setOriginalEmail(profile.email);
        }
      } catch {
        console.log("Unable to load profile");
      }
    }
  }, []);
  /* eslint-enable react-hooks/set-state-in-effect */

  // Save profile information
  const saveProfile = async () => {
    setError("");
    setSaved(false);

    if (!name.trim()) {
      setError("Please enter your full name.");
      return;
    }

    const emailPattern = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

    if (!emailPattern.test(email.trim())) {
      setError("Please enter a valid email address.");
      return;
    }

    const profile = {
      name: name.trim(),
      email: email.trim(),
    };

    if(token()){
      if(email.trim()!==originalEmail){setError("Your account email cannot be changed here.");return}
      try{await request('/users/me',{method:'PATCH',body:JSON.stringify({name:profile.name})})}
      catch{setError('Unable to update your profile.');return}
    }
    localStorage.setItem(
      "signbridge-profile",
      JSON.stringify(profile)
    );

    setName(profile.name);
    setEmail(profile.email);

    setOriginalName(profile.name);
    setOriginalEmail(profile.email);

    setEditMode(false);
    setSaved(true);
  };

  // Cancel editing
  const cancelEdit = () => {
    setName(originalName);
    setEmail(originalEmail);
    setError("");
    setEditMode(false);
  };

  // Generate avatar initials
  const initials = name
    .trim()
    .split(" ")
    .filter(Boolean)
    .map((word) => word[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();

  return (
    <Shell title="Profile">
      <div className="page">
        <div className="eyebrow">Account</div>

        <h1 className="page-title">Profile</h1>

        <p className="page-subtitle">
          Manage your basic account information.
        </p>

        <div
          className="card"
          style={{ marginTop: 26, maxWidth: 720 }}
        >
          {/* Profile Header */}
          <div
            style={{
              display: "flex",
              alignItems: "center",
              gap: 16,
              paddingBottom: 22,
              borderBottom: "1px solid var(--line)",
            }}
          >
            <div
              className="avatar"
              style={{
                width: 64,
                height: 64,
                fontSize: 22,
              }}
            >
              {initials || "U"}
            </div>

            <div>
              <h2 className="card-title">{name}</h2>

              <p className="muted" style={{ fontSize: 12 }}>
                Standard user
              </p>
            </div>
          </div>

          {/* Profile Form */}
          <div
            className="grid grid-2"
            style={{ marginTop: 22 }}
          >
            <div className="field">
              <label className="label">Full name</label>

              <input
                className="input"
                type="text"
                value={name}
                readOnly={!editMode}
                onChange={(e) => {
                  setName(e.target.value);
                  setSaved(false);
                }}
                placeholder="Enter your full name"
              />
            </div>

            <div className="field">
              <label className="label">Email</label>

              <input
                className="input"
                type="email"
                value={email}
                readOnly={!editMode}
                onChange={(e) => {
                  setEmail(e.target.value);
                  setSaved(false);
                }}
                placeholder="Enter your email"
              />
            </div>
          </div>

          {/* Error Message */}
          {error && (
            <p
              style={{
                color: "#dc2626",
                fontSize: 13,
                marginTop: 14,
              }}
            >
              {error}
            </p>
          )}

          {/* Success Message */}
          {saved && (
            <p
              style={{
                color: "#15803d",
                fontSize: 13,
                marginTop: 14,
              }}
            >
              ✓ Profile updated successfully!
            </p>
          )}

          {/* Action Buttons */}
          <div
            style={{
              display: "flex",
              gap: 10,
              marginTop: 24,
              flexWrap: "wrap",
            }}
          >
            {editMode ? (
              <>
                <button
                  className="btn btn-primary"
                  onClick={saveProfile}
                >
                  Save changes
                </button>

                <button
                  className="btn btn-secondary"
                  onClick={cancelEdit}
                >
                  Cancel
                </button>
              </>
            ) : (
              <button
                className="btn btn-primary"
                onClick={() => {
                  setEditMode(true);
                  setSaved(false);
                }}
              >
                Edit profile
              </button>
            )}
          </div>
        </div>
      </div>
    </Shell>
  );
}

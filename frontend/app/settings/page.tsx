
"use client";
import {token,request} from "@/components/api";

import { useEffect, useState } from "react";
import Shell from "@/components/Shell";

export default function Settings() {
  const [dark, setDark] = useState(false);
  const [notify, setNotify] = useState(true);
  const [language, setLanguage] = useState("English");
  const [speechSpeed, setSpeechSpeed] = useState("1");
  const [textSize, setTextSize] = useState("Medium");
  const [saved, setSaved] = useState(false);

  const [saveHistory,setSaveHistory]=useState(true)
  const [failure,setFailure]=useState("")
  // Load saved settings
  /* eslint-disable react-hooks/set-state-in-effect */
  useEffect(() => {
    if(token())request('/users/me/settings').then(x=>{setSaveHistory(x.save_history);setLanguage(x.preferred_language==="hi-IN"?"Hindi":"English")}).catch(()=>setFailure("Please sign in again."))
    if(!token())setSaveHistory(localStorage.getItem("signbridge-guest-history")!=="false")
    const stored = localStorage.getItem("signbridge-settings");

    if (stored) {
      try {
        const settings = JSON.parse(stored);

        setDark(settings.dark ?? false);
        setNotify(settings.notify ?? true);
        setLanguage(settings.language ?? "English");
        setSpeechSpeed(settings.speechSpeed ?? "1");
        setTextSize(settings.textSize ?? "Medium");
      } catch {
        console.log("Unable to load settings");
      }
    }
  }, []);
  /* eslint-enable react-hooks/set-state-in-effect */

  // Save settings
  const saveSettings = async () => {
    setFailure("")
    if(token())try{await request('/users/me/settings',{method:'PUT',body:JSON.stringify({save_history:saveHistory,preferred_language:language==='Hindi'?'hi-IN':'en-IN'})})}
    catch{setFailure('Could not save your account preferences.');return}
    if(!token())localStorage.setItem('signbridge-guest-history',String(saveHistory))
    const settings = {
      dark,
      notify,
      language,
      speechSpeed,
      textSize,
    };

    localStorage.setItem(
      "signbridge-settings",
      JSON.stringify(settings)
    );

    setSaved(true);
  };

  // Reset settings
  const resetSettings = () => {
    setSaveHistory(true);
    setDark(false);
    setNotify(true);
    setLanguage("English");
    setSpeechSpeed("1");
    setTextSize("Medium");
    setSaved(false);

    localStorage.removeItem("signbridge-settings");
    if(token())request('/users/me/settings',{method:'PUT',body:JSON.stringify({save_history:true,preferred_language:'en-IN'})}).catch(()=>setFailure('Could not reset account preferences.'))
    else localStorage.removeItem('signbridge-guest-history')
  };

  const toggleStyle = {
    minWidth: 75,
  };

  return (
    <Shell title="Settings">
      <div className="page">
        <div className="eyebrow">Preferences</div>

        <h1 className="page-title">Settings</h1>
        <label><input type="checkbox" checked={saveHistory} onChange={e=>{setSaveHistory(e.target.checked);setSaved(false)}}/> Save accepted translations to history</label>
        {failure&&<p role="alert">{failure}</p>}

        <p className="page-subtitle">
          Control how the SignBridge interface behaves.
        </p>

        <div
          className="card"
          style={{ marginTop: 26, maxWidth: 760 }}
        >
          {/* Appearance */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Appearance
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Choose your appearance preference
              </div>
            </div>

            <button
              className="btn btn-secondary"
              style={toggleStyle}
              onClick={() => {
                setDark(!dark);
                setSaved(false);
              }}
            >
              {dark ? "Dark" : "Light"}
            </button>
          </div>

          {/* Notifications */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Notifications
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Receive session and service updates
              </div>
            </div>

            <button
              className="btn btn-secondary"
              style={toggleStyle}
              onClick={() => {
                setNotify(!notify);
                setSaved(false);
              }}
            >
              {notify ? "On" : "Off"}
            </button>
          </div>

          {/* Language */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Language
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Preferred interface language
              </div>
            </div>

            <select
              className="input"
              style={{ width: 130 }}
              value={language}
              onChange={(e) => {
                setLanguage(e.target.value);
                setSaved(false);
              }}
            >
              <option value="English">English</option>
              <option value="Hindi">Hindi</option>
            </select>
          </div>

          {/* Speech Speed */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Speech Speed
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Control text-to-speech speed
              </div>
            </div>

            <select
              className="input"
              style={{ width: 130 }}
              value={speechSpeed}
              onChange={(e) => {
                setSpeechSpeed(e.target.value);
                setSaved(false);
              }}
            >
              <option value="0.75">Slow</option>
              <option value="1">Normal</option>
              <option value="1.25">Fast</option>
              <option value="1.5">Very fast</option>
            </select>
          </div>

          {/* Text Size */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Text Size
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Preferred interface text size
              </div>
            </div>

            <select
              className="input"
              style={{ width: 130 }}
              value={textSize}
              onChange={(e) => {
                setTextSize(e.target.value);
                setSaved(false);
              }}
            >
              <option value="Small">Small</option>
              <option value="Medium">Medium</option>
              <option value="Large">Large</option>
            </select>
          </div>

          {/* Camera and Microphone */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Camera & Microphone
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Manage permissions through your browser
              </div>
            </div>

            <button
              className="btn btn-secondary"
              onClick={() => {
                window.open(
                  "https://support.google.com/chrome/answer/2693767",
                  "_blank"
                );
              }}
            >
              Help
            </button>
          </div>

          {/* Account Security */}
          <div className="history-row">
            <div>
              <strong style={{ fontSize: 14 }}>
                Account Security
              </strong>

              <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                Authentication settings will be available
                after backend integration
              </div>
            </div>

            <span className="muted" style={{ fontSize: 12 }}>
              Coming soon
            </span>
          </div>

          {/* Messages */}
          {saved && (
            <p
              style={{
                color: "#15803d",
                fontSize: 13,
                marginTop: 18,
              }}
            >
              ✓ Settings saved successfully!
            </p>
          )}

          {/* Action Buttons */}
          <div
            style={{
              display: "flex",
              gap: 10,
              flexWrap: "wrap",
              marginTop: 24,
            }}
          >
            <button
              className="btn btn-primary"
              onClick={saveSettings}
            >
              Save Settings
            </button>

            <button
              className="btn btn-secondary"
              onClick={resetSettings}
            >
              Reset to Default
            </button>
          </div>
        </div>
      </div>
    </Shell>
  );
}

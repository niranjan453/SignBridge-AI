"use client";
import {historyItems,token,request} from "@/components/api";

import { useEffect, useState } from "react";
import Shell from "@/components/Shell";

type HistoryType = "Sign → Text" | "Text → Sign";

interface HistoryItem {
  id: string;
  type: HistoryType;
  result: string;
  time: string;
}

export default function HistoryPage() {
const [history, setHistory] =
  useState<HistoryItem[]>([]);

  const [error,setError]=useState("")
  useEffect(()=>{historyItems().then(setHistory).catch(()=>setError("Could not load history. Please sign in again."))},[])
  const remove=async(id?:string)=>{
    try{
      if(token())await request('/history'+(id?'/'+id:''),{method:'DELETE'})
      const next=id?history.filter(item=>item.id!==id):[]
      if(!token())localStorage.setItem("signbridge-history",JSON.stringify(next))
      setHistory(next)
    }catch{setError("History could not be updated.")}
  }
  const deleteItem=(id:string)=>remove(id)
  const clearHistory=()=>{if(history.length&&window.confirm("Clear translation history?"))void remove()}

  return (
    <Shell title="History">
      <div className="page">

        {error&&<p role="alert">{error}</p>}
        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "flex-end",
            gap: 20,
            flexWrap: "wrap",
          }}
        >
          <div>
            <div className="eyebrow">
              Communication history
            </div>

            <h1 className="page-title">
              Translation History
            </h1>

            <p className="page-subtitle">
              View your recent SignBridge communication
              sessions.
            </p>
          </div>

          {history.length > 0 && (
            <button
              className="btn btn-secondary"
              onClick={clearHistory}
            >
              Clear history
            </button>
          )}
        </div>

        {/* HISTORY */}
        <div
          className="card"
          style={{
            marginTop: 26,
            padding: 0,
            overflow: "hidden",
          }}
        >
          {history.length === 0 ? (
            <div
              style={{
                padding: "70px 25px",
                textAlign: "center",
              }}
            >
              <div
                style={{
                  fontSize: 35,
                  marginBottom: 12,
                }}
              >
                ↺
              </div>

              <h3
                style={{
                  margin: 0,
                  fontSize: 17,
                }}
              >
                No translation history
              </h3>

              <p
                className="muted"
                style={{
                  fontSize: 13,
                  marginTop: 7,
                }}
              >
                Your completed communication sessions
                will appear here.
              </p>
            </div>
          ) : (
            <>
              {/* LIST HEADER */}
              <div
                style={{
                  padding: "18px 22px",
                  borderBottom:
                    "1px solid #e7eaf0",
                }}
              >
                <strong>
                  Recent sessions
                </strong>

                <div
                  className="muted"
                  style={{
                    fontSize: 12,
                    marginTop: 4,
                  }}
                >
                  {history.length}{" "}
                  {history.length === 1
                    ? "session"
                    : "sessions"}
                </div>
              </div>

              {/* ITEMS */}
              {history.map((item) => (
                <div
                  key={item.id}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    gap: 15,
                    padding: "18px 22px",
                    borderBottom:
                      "1px solid #eef0f4",
                  }}
                >
                  {/* ICON */}
                  <div
                    style={{
                      width: 42,
                      height: 42,
                      borderRadius: 12,
                      background:
                        item.type ===
                        "Sign → Text"
                          ? "#eef2fb"
                          : "#f4f1eb",
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "center",
                      fontWeight: 700,
                      color: "#243b70",
                      flexShrink: 0,
                    }}
                  >
                    {item.type ===
                    "Sign → Text"
                      ? "S"
                      : "T"}
                  </div>

                  {/* RESULT */}
                  <div
                    style={{
                      flex: 1,
                      minWidth: 0,
                    }}
                  >
                    <div
                      style={{
                        fontSize: 14,
                        fontWeight: 700,
                        color: "#172033",
                      }}
                    >
                      {item.result}
                    </div>

                    <div
                      className="muted"
                      style={{
                        fontSize: 12,
                        marginTop: 4,
                      }}
                    >
                      {item.type}
                    </div>
                  </div>

                  {/* TIME */}
                  <div
                    className="muted"
                    style={{
                      fontSize: 12,
                      whiteSpace: "nowrap",
                    }}
                  >
                    {item.time}
                  </div>

                  {/* DELETE */}
                  <button
                    onClick={() =>
                      deleteItem(item.id)
                    }
                    title="Delete session"
                    aria-label={`Delete ${item.result}`}
                    style={{
                      border: "none",
                      background: "transparent",
                      cursor: "pointer",
                      color: "#8a92a1",
                      fontSize: 18,
                      padding: 5,
                    }}
                  >
                    ×
                  </button>
                </div>
              ))}
            </>
          )}
        </div>

        {/* INFORMATION */}
        <div
          className="card"
          style={{
            marginTop: 18,
            background: "#f8f9fc",
          }}
        >
          <strong style={{ fontSize: 13 }}>
            Local history
          </strong>

          <p
            className="muted"
            style={{
              fontSize: 12,
              lineHeight: 1.5,
              margin: "5px 0 0",
            }}
          >
            Translation history is currently stored
            locally in your browser. It can later be
            connected to the backend history API.
          </p>
        </div>

      </div>
    </Shell>
  );
}

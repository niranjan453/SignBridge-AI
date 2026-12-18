"use client";
import {clearAccount,token,request} from "./api";
import {useEffect,useState} from "react";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";

const links = [
  ["⌂", "Dashboard", "/dashboard"],
  ["◉", "Sign to Text", "/sign-to-text"],
  ["Aa", "Text to Sign", "/text-to-sign"],
  ["↺", "History", "/history"],
];
const secondary = [["♙", "Profile", "/profile"], ["⚙", "Settings", "/settings"]];

export default function Shell({ children, title }: { children: React.ReactNode; title?: string }) {
  const router=useRouter()
  const [name,setName]=useState("Guest")
  useEffect(()=>{const profile=localStorage.getItem('signbridge-profile');if(profile)queueMicrotask(()=>setName(JSON.parse(profile).name||'Guest'))},[])
  async function logout(){
    try{if(token())await request('/auth/logout',{method:'POST'})}finally{clearAccount();router.replace('/login')}
  }
  const pathname = usePathname();
  const active = (href: string) => pathname === href;
  return <div className="app-shell">
    <aside className="sidebar">
      <Link href="/dashboard" className="brand"><div className="brand-mark">S</div><div><div className="brand-name">SignBridge</div><div className="brand-sub">AI Communication</div></div></Link>
      <div className="nav-section">Workspace</div>
      {links.map(([icon,label,href]) => <Link key={href} href={href} className={`nav-link ${active(href)?"active":""}`}><span className="nav-icon">{icon}</span><span>{label}</span></Link>)}
      <div className="nav-section">Account</div>
      {secondary.map(([icon,label,href]) => <Link key={href} href={href} className={`nav-link ${active(href)?"active":""}`}><span className="nav-icon">{icon}</span><span>{label}</span></Link>)}
      <div className="sidebar-bottom"><Link href="/login" onClick={e=>{e.preventDefault();void logout()}} className="nav-link"><span className="nav-icon">↪</span><span>Sign out</span></Link><div className="user-mini"><div className="avatar">{name[0]}</div><div><strong>{name}</strong><span>Standard user</span></div></div></div>
    </aside>
    <main className="main">
      <header className="topbar"><div className="crumb">SignBridge AI {title ? ` / ${title}` : ""}</div><div className="top-actions"><button className="icon-btn" aria-label="Notifications">♢</button><Link href="/profile" className="avatar">{name[0]}</Link></div></header>
      {children}
      <nav className="mobile-nav"><Link href="/dashboard"><strong>⌂</strong>Home</Link><Link href="/sign-to-text"><strong>◉</strong>Camera</Link><Link href="/text-to-sign"><strong>Aa</strong>Sign</Link><Link href="/history"><strong>↺</strong>History</Link></nav>
    </main>
  </div>;
}

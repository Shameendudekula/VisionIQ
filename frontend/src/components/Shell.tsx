"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { usePathname } from "next/navigation";
import { Activity, LockKeyhole, Menu, X, Boxes, ChevronRight, Video, Camera, Gauge, Image as ImageIcon, LayoutDashboard, Settings2 } from "lucide-react";
import { Wordmark } from "./Account";
import { api } from "@/lib/api";
const links = [
  { label: "Overview", href: "/", icon: LayoutDashboard, group: "WORKSPACE" },
  { label: "Image Lab", href: "/images", icon: ImageIcon, group: "WORKSPACE" },
  { label: "Video Lab", href: "/video", icon: Video, group: "WORKSPACE" },
  { label: "Live detection", href: "/live", icon: Camera, group: "WORKSPACE" },
  { label: "Performance", href: "/performance", icon: Gauge, group: "INTELLIGENCE" },
  { label: "Analysis jobs", href: "/jobs", icon: Activity, group: "WORKSPACE" },
  { label: "Model Lab", href: "/models", icon: Boxes, group: "INTELLIGENCE" },
  { label: "Settings", href: "/settings", icon: Settings2, group: "PREFERENCES" },
];
export default function Shell({ children }: {
  children: React.ReactNode;
}) {
  const path = usePathname();
  const [menuOpen, setMenuOpen] = useState(false);
  const [email, setEmail] = useState<string | null>(null);
  const [error, fail] = useState("");
  useEffect(() => {
    api<{email:string;display_name:string;theme:string}>("/auth/me").then(user => { document.documentElement.dataset.theme = user.theme; setEmail(user.display_name || user.email); })
      .catch(e => fail(e.message));
  }, []);
  if (error)
    return <main className="panel" role="alert">{error} <Link href="/login">Sign in</Link></main>;
  if (email === null)
    return <div className="workspace-opening" role="status"><Wordmark /><span>Opening workspace…</span></div>;
  const initials = Array.from(email.trim())[0]?.toLocaleUpperCase() || "V";
  return <div className="app-frame">
    <aside className="sidebar">
      <div className="brand-row">
        <Link href="/" className="brand" aria-label="VisionIQ home"><Wordmark /></Link>
        <button type="button" className="workspace-menu" aria-label="Workspace menu"
          aria-expanded={menuOpen} aria-controls="mobile-pages" onClick={() => setMenuOpen(open => !open)}>
          {menuOpen ? <X size={21} /> : <Menu size={21} />}
        </button>
      </div>
      <div className="workspace-switch">
        <span className="workspace-avatar"><Boxes size={18}/></span>
        <span><b>Vision lab</b><small>Personal workspace</small></span>
      </div>
      {(["WORKSPACE", "INTELLIGENCE", "PREFERENCES"] as const).map(group => <div className="nav-group" key={group}>
        <div className="nav-label">{group}</div>
        {links.filter(x => x.group === group).map(item => {
          const Icon = item.icon; const active = path === item.href; return <Link key={item.href} href={item.href} aria-current={path === item.href ? "page" : undefined} className={`side-link ${active ? "active" : ""}`}>
            <Icon size={17} />
            <span>{item.label}</span>
            {active && <span className="active-dot" />}
          </Link>;
        })}
      </div>)}
      <nav id="mobile-pages" className="mobile-nav" aria-label="Workspace" hidden={!menuOpen}>
        {links.map(item => {
          const Icon = item.icon; return <Link key={item.href} href={item.href} onClick={() => setMenuOpen(false)} aria-current={path === item.href ? "page" : undefined} className={path === item.href ? "active" : ""}>
            <Icon size={14} />
            {item.label}
          </Link>;
        })}
      </nav>
      <div className="sidebar-bottom">
        <div className="profile-row">
          <div className="profile-avatar">{initials}</div>
          <div><b>{email}</b><small>Private workspace</small></div>
          <Link href="/settings" aria-label="Open settings"><Settings2 size={17} /></Link>
        </div>
      </div>
    </aside>
    <main className="main-panel">
      <header className="topbar">
        <div className="breadcrumbs">
          <span>Workspace</span>
          <ChevronRight size={14} />
          <b>{links.find(x => x.href === path)?.label || "VisionIQ"}</b>
        </div>
        <div className="topbar-right">
          <span className="system-pill"><LockKeyhole size={13} /> Private workspace</span>
          <Link className="top-avatar" href="/settings" aria-label="Profile settings">{initials}</Link>
        </div>
      </header>
      <div className="page-content" key={path}>
        {children}
        <footer className="app-footer">
          <span>VISIONIQ · COMPUTER VISION WORKSPACE</span>
          <span>Model scores are not calibrated probabilities.</span>
        </footer>
      </div>
    </main>
  </div>;
}

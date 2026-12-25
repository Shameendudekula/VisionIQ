import type { Metadata } from "next";
import "./globals.css";
import "./account.css";
import "./workspace.css";
export const metadata: Metadata = { icons: {icon: {url: "/favicon.ico", type: "image/svg+xml"}}, title: "VisionIQ — Computer Vision Lab", description: "A practical computer vision workspace" };
export default function RootLayout({ children }: Readonly<{
  children: React.ReactNode;
}>) { return <html lang="en"><body>{children}</body></html>; }

import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "XAUUSDm Dual-Edge Terminal",
  description:
    "Analisis XAUUSDm real-time dengan M1 Momentum Break Base (24 jam) & M3 FVG Pullback, lengkap dengan Aba-Aba & Riwayat Trade otomatis.",
  manifest: "/manifest.json",
};

export const viewport: Viewport = {
  themeColor: "#ffffff",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="id">
      <body className="antialiased bg-slate-100 text-slate-900">{children}</body>
    </html>
  );
}

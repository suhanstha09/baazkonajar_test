import type { Metadata, Viewport } from 'next';
import type { ReactNode } from 'react';
import './globals.css';

export const metadata: Metadata = {
  title: 'Nepal Police — CCTV Monitoring Console',
  description:
    'Nepal Police centralized live camera surveillance console.',
};

export const viewport: Viewport = {
  themeColor: '#003893',
  width: 'device-width',
  initialScale: 1,
};

export default function RootLayout({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased">{children}</body>
    </html>
  );
}

import type { Metadata } from "next";
export const metadata: Metadata = { title: "ContextGuard — Enterprise RAG", description: "Compliant RAG for regulated industries" };
export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, fontFamily: "'Inter', system-ui, sans-serif", background: "#0A0F0A", color: "#D4E6D4" }}>
        {children}
      </body>
    </html>
  );
}

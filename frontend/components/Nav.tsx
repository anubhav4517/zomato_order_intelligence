"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import { Bike, Gauge, Info, LayoutDashboard, MessageCircle, ShieldAlert } from "lucide-react";

const LINKS = [
  { href: "/", label: "Dashboard", icon: LayoutDashboard },
  { href: "/eta", label: "ETA predictor", icon: Gauge },
  { href: "/cancel-risk", label: "Cancel risk", icon: ShieldAlert },
  { href: "/support", label: "Support chat", icon: MessageCircle },
  { href: "/info", label: "Model info", icon: Info },
];

export default function Nav() {
  const path = usePathname();
  return (
    <header className="sticky top-0 z-20 border-b border-white/5 bg-black/30 backdrop-blur-xl">
      <nav className="mx-auto flex max-w-6xl items-center gap-2 overflow-x-auto px-4 py-3">
        <Link href="/" className="mr-4 flex shrink-0 items-center gap-2 font-semibold">
          <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-[#e23744] to-[#ff7a59] shadow-lg shadow-red-900/40">
            <Bike size={18} />
          </span>
          <span className="hidden sm:inline">Order Intelligence</span>
        </Link>
        {LINKS.map(({ href, label, icon: Icon }) => {
          const active = href === "/" ? path === "/" : path.startsWith(href);
          return (
            <Link key={href} href={href} className="relative shrink-0 rounded-xl px-3 py-2 text-sm text-muted hover:text-fg">
              {active && (
                <motion.span
                  layoutId="nav-pill"
                  className="absolute inset-0 rounded-xl bg-accent/20 ring-1 ring-accent/40"
                  transition={{ type: "spring", stiffness: 400, damping: 32 }}
                />
              )}
              <span className={`relative flex items-center gap-2 ${active ? "text-fg" : ""}`}>
                <Icon size={16} />
                {label}
              </span>
            </Link>
          );
        })}
      </nav>
    </header>
  );
}

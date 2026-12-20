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
  const path = usePathname() ?? "/";

  return (
    <header className="sticky top-0 z-30 border-b border-white/[0.06] bg-black/40 backdrop-blur-xl supports-[backdrop-filter]:bg-black/25">
      {/* thin brand glow line along the bottom edge */}
      <div className="pointer-events-none absolute inset-x-0 bottom-0 h-px bg-gradient-to-r from-transparent via-[#e23744]/50 to-transparent" />

      <nav
        aria-label="Main"
        className="mx-auto flex h-16 max-w-6xl items-center gap-4 px-4 sm:px-6"
      >
        {/* Brand */}
        <Link
          href="/"
          className="group flex shrink-0 items-center gap-2.5 rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60"
        >
          <span className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-[#e23744] to-[#ff7a59] text-white shadow-lg shadow-red-900/40 transition-transform duration-200 group-hover:scale-105">
            <Bike size={18} strokeWidth={2.25} />
          </span>
          <span className="hidden flex-col leading-tight sm:flex">
            <span className="text-[15px] font-semibold tracking-tight text-fg">Order Intelligence</span>
            <span className="text-[11px] font-medium uppercase tracking-[0.14em] text-muted">Zomato</span>
          </span>
        </Link>

        {/* Divider */}
        <span className="hidden h-6 w-px shrink-0 bg-white/10 sm:block" />

        {/* Links */}
        <ul className="flex min-w-0 flex-1 items-center gap-1 overflow-x-auto [scrollbar-width:none] [&::-webkit-scrollbar]:hidden">
          {LINKS.map(({ href, label, icon: Icon }) => {
            const active = href === "/" ? path === "/" : path.startsWith(href);
            return (
              <li key={href} className="shrink-0">
                <Link
                  href={href}
                  aria-current={active ? "page" : undefined}
                  title={label}
                  className={`relative flex h-9 items-center rounded-lg px-2.5 text-sm font-medium transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 md:px-3 ${
                    active ? "text-fg" : "text-muted hover:bg-white/[0.04] hover:text-fg"
                  }`}
                >
                  {active && (
                    <motion.span
                      layoutId="nav-pill"
                      className="absolute inset-0 rounded-lg bg-accent/15 ring-1 ring-inset ring-accent/40"
                      transition={{ type: "spring", stiffness: 400, damping: 32 }}
                    />
                  )}
                  <span className="relative flex items-center gap-2 whitespace-nowrap">
                    <Icon size={16} className={active ? "text-accent" : ""} />
                    {/* icons only on small screens, labels from md up */}
                    <span className="hidden md:inline">{label}</span>
                    <span className="sr-only md:hidden">{label}</span>
                  </span>
                </Link>
              </li>
            );
          })}
        </ul>
      </nav>
    </header>
  );
}
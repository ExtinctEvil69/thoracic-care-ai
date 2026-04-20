"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { motion, AnimatePresence } from "framer-motion";
import { cn } from "@/lib/utils";
import { hoverLift, ease, duration } from "@/lib/motion";
import {
  Activity,
  Stethoscope,
  Wind,
  Shield,
  Heart,
  HeartPulse,
  MessageCircle,
  ChevronLeft,
  Info,
  Home,
} from "lucide-react";

const navSections = [
  {
    label: "Overview",
    items: [
      { href: "/", label: "Dashboard", icon: Home },
      { href: "/about", label: "About Models", icon: Info },
    ],
  },
  {
    label: "Image Analysis",
    items: [
      { href: "/chest-xray", label: "Chest X-ray", icon: Stethoscope },
      { href: "/lung-disease", label: "Lung Disease", icon: Wind },
      { href: "/pneumonia", label: "Pneumonia", icon: Stethoscope },
      { href: "/skin-cancer", label: "Skin Cancer", icon: Shield },
    ],
  },
  {
    label: "Clinical Data",
    items: [
      { href: "/heart-disease", label: "Heart Disease", icon: Heart },
      { href: "/heart-failure", label: "Heart Failure", icon: HeartPulse },
    ],
  },
  {
    label: "Intelligence",
    items: [
      { href: "/chat", label: "AI Assistant", icon: MessageCircle },
    ],
  },
];

interface SidebarProps {
  collapsed: boolean;
  onToggle: () => void;
}

export default function Sidebar({ collapsed, onToggle }: SidebarProps) {
  const pathname = usePathname();

  return (
    <motion.aside
      initial={false}
      animate={{ width: collapsed ? 72 : 260 }}
      transition={{ duration: duration.normal, ease: ease.out }}
      className="fixed left-0 top-0 bottom-0 z-40 flex flex-col border-r border-border bg-surface-1"
    >
      {/* Logo */}
      <div className="flex h-16 items-center justify-between px-4 border-b border-border">
        <Link href="/" className="flex items-center gap-2.5 overflow-hidden">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-primary/10">
            <Activity className="h-5 w-5 text-primary" />
          </div>
          <AnimatePresence>
            {!collapsed && (
              <motion.span
                initial={{ opacity: 0, width: 0 }}
                animate={{ opacity: 1, width: "auto" }}
                exit={{ opacity: 0, width: 0 }}
                transition={{ duration: duration.fast, ease: ease.out }}
                className="font-semibold text-foreground whitespace-nowrap overflow-hidden"
              >
                Medi<span className="text-primary">Care</span> AI
              </motion.span>
            )}
          </AnimatePresence>
        </Link>
        <button
          onClick={onToggle}
          className="hidden lg:flex h-7 w-7 items-center justify-center rounded-lg text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
          aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
        >
          <motion.div
            animate={{ rotate: collapsed ? 180 : 0 }}
            transition={{ duration: duration.fast, ease: ease.snap }}
          >
            <ChevronLeft className="h-4 w-4" />
          </motion.div>
        </button>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto py-4 px-3 space-y-6">
        {navSections.map((section) => (
          <div key={section.label}>
            <AnimatePresence>
              {!collapsed && (
                <motion.div
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  exit={{ opacity: 0 }}
                  transition={{ duration: duration.fast }}
                  className="px-3 mb-2 text-[10px] font-semibold uppercase tracking-[0.1em] text-muted-foreground/60"
                >
                  {section.label}
                </motion.div>
              )}
            </AnimatePresence>
            <div className="space-y-0.5">
              {section.items.map((item) => {
                const Icon = item.icon;
                const active = pathname === item.href;
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    data-active={active}
                    className={cn(
                      "nav-link group flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-all",
                      collapsed && "justify-center px-0",
                      active
                        ? "bg-primary/8 text-primary"
                        : "text-muted-foreground hover:text-foreground hover:bg-muted/60"
                    )}
                    title={collapsed ? item.label : undefined}
                  >
                    <Icon
                      className={cn(
                        "h-[18px] w-[18px] shrink-0 transition-colors",
                        active ? "text-primary" : "text-muted-foreground group-hover:text-foreground"
                      )}
                    />
                    <AnimatePresence>
                      {!collapsed && (
                        <motion.span
                          initial={{ opacity: 0, width: 0 }}
                          animate={{ opacity: 1, width: "auto" }}
                          exit={{ opacity: 0, width: 0 }}
                          transition={{ duration: duration.fast, ease: ease.out }}
                          className="whitespace-nowrap overflow-hidden"
                        >
                          {item.label}
                        </motion.span>
                      )}
                    </AnimatePresence>
                  </Link>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Bottom status */}
      <div className="border-t border-border p-3">
        <div className={cn(
          "flex items-center gap-2.5 rounded-xl bg-muted/40 px-3 py-2.5",
          collapsed && "justify-center px-2"
        )}>
          <div className="h-2 w-2 rounded-full bg-success shrink-0 animate-pulse" />
          <AnimatePresence>
            {!collapsed && (
              <motion.span
                initial={{ opacity: 0, width: 0 }}
                animate={{ opacity: 1, width: "auto" }}
                exit={{ opacity: 0, width: 0 }}
                transition={{ duration: duration.fast }}
                className="text-xs text-muted-foreground whitespace-nowrap overflow-hidden"
              >
                Models Online
              </motion.span>
            )}
          </AnimatePresence>
        </div>
      </div>
    </motion.aside>
  );
}

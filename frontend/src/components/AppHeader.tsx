"use client";

import { usePathname } from "next/navigation";
import { motion } from "framer-motion";
import {
  Moon,
  Sun,
  Menu,
  Stethoscope,
  Wind,
  Shield,
  Heart,
  HeartPulse,
  MessageCircle,
  Home,
  Info,
} from "lucide-react";

const pageTitles: Record<string, { title: string; subtitle: string; icon: React.ElementType }> = {
  "/": { title: "Dashboard", subtitle: "AI-Powered Medical Screening", icon: Home },
  "/about": { title: "About Models", subtitle: "Architecture & Performance", icon: Info },
  "/chest-xray": { title: "Chest X-ray Scanner", subtitle: "14-Condition Analysis", icon: Stethoscope },
  "/lung-disease": { title: "Lung Disease", subtitle: "4-Class Classification", icon: Wind },
  "/pneumonia": { title: "Pneumonia Detection", subtitle: "Binary Classification", icon: Stethoscope },
  "/skin-cancer": { title: "Skin Lesion Analysis", subtitle: "7-Class Classification", icon: Shield },
  "/heart-disease": { title: "Heart Disease Risk", subtitle: "Clinical Risk Assessment", icon: Heart },
  "/heart-failure": { title: "Heart Failure", subtitle: "Survival Prediction", icon: HeartPulse },
  "/chat": { title: "AI Assistant", subtitle: "Medical Intelligence", icon: MessageCircle },
};

interface AppHeaderProps {
  dark: boolean;
  onToggleDark: () => void;
  onMobileMenuToggle: () => void;
}

export default function AppHeader({ dark, onToggleDark, onMobileMenuToggle }: AppHeaderProps) {
  const pathname = usePathname();
  const page = pageTitles[pathname] || pageTitles["/"];
  const Icon = page.icon;

  return (
    <header className="sticky top-0 z-30 flex h-16 items-center justify-between border-b border-border bg-surface-1/80 backdrop-blur-xl px-6">
      {/* Left — mobile menu + page title */}
      <div className="flex items-center gap-4">
        <button
          onClick={onMobileMenuToggle}
          className="lg:hidden flex h-9 w-9 items-center justify-center rounded-xl text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
          aria-label="Toggle menu"
        >
          <Menu className="h-5 w-5" />
        </button>

        <motion.div
          key={pathname}
          initial={{ opacity: 0, x: -8 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.25, ease: [0.22, 1, 0.36, 1] }}
          className="flex items-center gap-3"
        >
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-primary/8 text-primary">
            <Icon className="h-[18px] w-[18px]" />
          </div>
          <div>
            <h1 className="text-sm font-semibold text-foreground leading-tight">{page.title}</h1>
            <p className="text-[11px] text-muted-foreground leading-tight">{page.subtitle}</p>
          </div>
        </motion.div>
      </div>

      {/* Right — actions */}
      <div className="flex items-center gap-2">
        <button
          onClick={onToggleDark}
          className="flex h-9 w-9 items-center justify-center rounded-xl text-muted-foreground hover:text-foreground hover:bg-muted transition-colors"
          aria-label="Toggle theme"
        >
          {dark ? <Sun className="h-[18px] w-[18px]" /> : <Moon className="h-[18px] w-[18px]" />}
        </button>
      </div>
    </header>
  );
}

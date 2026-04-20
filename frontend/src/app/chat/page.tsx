"use client";

import { useState, useRef, useEffect } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  MessageCircle,
  Send,
  Loader2,
  Bot,
  User,
  Trash2,
  AlertCircle,
  Sparkles,
  Database,
  Zap,
} from "lucide-react";
import { API_BASE } from "@/lib/utils";
import { fadeUp, ease, duration } from "@/lib/motion";

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
}

interface HealthStatus {
  status: string;
  model: string;
  model_loaded: boolean;
  backend?: string;
  rag_enabled?: boolean;
  gemini_configured?: boolean;
}

const SUGGESTIONS = [
  "What does a high ejection fraction mean for heart failure?",
  "Explain the 14 conditions the chest X-ray scanner detects",
  "What are the ABCDE criteria for melanoma?",
  "How does the heart disease risk score work?",
  "What are the differences between viral and bacterial pneumonia?",
  "Explain what pleural effusion is and when it's dangerous",
];

function formatAssistantText(text: string) {
  return text
    .replace(/\*\*(.*?)\*\*/g, "$1")
    .replace(/__(.*?)__/g, "$1")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/^#{1,6}\s*/gm, "")
    .replace(/^\s*[-*]\s+/gm, "• ")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

export default function ChatPage() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const isAvailable = health?.status === "available";
  const backendLabel =
    health?.backend === "gemini"
      ? `Gemini (${health.model})`
      : health?.backend === "ollama"
      ? `Ollama (${health.model})`
      : "Offline";

  useEffect(() => {
    fetch(`${API_BASE}/api/chat/health`)
      .then((r) => r.json())
      .then((d: HealthStatus) => setHealth(d))
      .catch(() =>
        setHealth({ status: "unavailable", model: "", model_loaded: false })
      );
  }, []);

  useEffect(() => {
    scrollRef.current?.scrollTo({
      top: scrollRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages]);

  async function sendMessage(text?: string) {
    const content = text || input.trim();
    if (!content || streaming) return;

    setInput("");
    setError(null);

    const userMsg: Message = {
      id: Date.now().toString(),
      role: "user",
      content,
    };
    const assistantMsg: Message = {
      id: (Date.now() + 1).toString(),
      role: "assistant",
      content: "",
    };

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setStreaming(true);

    try {
      const allMessages = [...messages, userMsg].map((m) => ({
        role: m.role,
        content: m.content,
      }));
      const res = await fetch(`${API_BASE}/api/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ messages: allMessages }),
      });

      if (!res.ok) throw new Error("Failed to connect to AI assistant");

      const reader = res.body?.getReader();
      const decoder = new TextDecoder();
      if (!reader) throw new Error("No response stream");

      let buffer = "";
      let streamFailed = false;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (line.startsWith("data: ")) {
            try {
              const data = JSON.parse(line.slice(6));
              if (data.error) {
                setError(data.error);
                streamFailed = true;
                await reader.cancel();
                break;
              }
              if (data.content) {
                setMessages((prev) =>
                  prev.map((m) =>
                    m.id === assistantMsg.id
                      ? { ...m, content: m.content + data.content }
                      : m
                  )
                );
              }
            } catch {
              /* skip malformed */
            }
          }
        }

        if (streamFailed) break;
      }

      if (streamFailed) {
        setMessages((prev) =>
          prev.filter((m) => m.id !== assistantMsg.id || m.content.length > 0)
        );
      }
    } catch (e) {
      setError(
        e instanceof Error ? e.message : "Failed to get a response"
      );
      setMessages((prev) =>
        prev.filter(
          (m) => m.id !== assistantMsg.id || m.content.length > 0
        )
      );
    } finally {
      setStreaming(false);
      inputRef.current?.focus();
    }
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  }

  return (
    <div className="flex flex-col h-[calc(100vh-4rem)]">
      {/* Messages */}
      <div ref={scrollRef} className="flex-1 overflow-y-auto">
        <div className="mx-auto max-w-3xl px-4 py-6 sm:px-6">
          {messages.length === 0 ? (
            <div className="flex flex-col items-center justify-center h-full min-h-[50vh]">
              <div className="relative mb-8">
                <div className="flex h-16 w-16 items-center justify-center rounded-2xl bg-primary/8 text-primary">
                  <Bot className="h-8 w-8" />
                </div>
                <div
                  className={`absolute -bottom-1 -right-1 h-4 w-4 rounded-full border-2 border-background ${
                    isAvailable
                      ? "bg-success"
                      : health?.status === "unavailable"
                      ? "bg-destructive"
                      : "bg-warning animate-pulse"
                  }`}
                />
              </div>

              <h2 className="text-lg font-semibold text-foreground mb-1">
                Medical AI Assistant
              </h2>
              <p className="text-xs text-muted-foreground text-center max-w-sm mb-4">
                Ask about medical conditions, screening results, risk
                factors, treatments, or how MediCare AI tools work.
              </p>

              {/* Status badges */}
              <div className="flex items-center gap-2 mb-8">
                {health?.rag_enabled && (
                  <div className="inline-flex items-center gap-1.5 rounded-full border border-primary/20 bg-primary/5 px-3 py-1 text-[10px] font-medium text-primary">
                    <Database className="h-3 w-3" />
                    RAG Knowledge Base
                  </div>
                )}
                {health?.backend && health.backend !== "none" && (
                  <div className="inline-flex items-center gap-1.5 rounded-full border border-accent/20 bg-accent/5 px-3 py-1 text-[10px] font-medium text-accent">
                    <Zap className="h-3 w-3" />
                    {health.backend === "gemini" ? "Google Gemini" : "Ollama Local"}
                  </div>
                )}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5 w-full max-w-lg">
                {SUGGESTIONS.map((s) => (
                  <button
                    key={s}
                    onClick={() => sendMessage(s)}
                    disabled={streaming || !isAvailable}
                    className="group text-left rounded-xl border border-border bg-surface-1 p-3 text-xs text-muted-foreground hover:text-foreground hover:border-primary/20 hover:bg-surface-2/50 transition-all disabled:opacity-40"
                  >
                    <Sparkles className="h-3 w-3 text-primary/50 group-hover:text-primary mb-1.5 transition-colors" />
                    {s}
                  </button>
                ))}
              </div>

              <div className="mt-6 flex items-center gap-1.5 text-[10px] text-muted-foreground/60">
                <div
                  className={`h-1.5 w-1.5 rounded-full ${
                    isAvailable
                      ? "bg-success"
                      : health?.status === "unavailable"
                      ? "bg-destructive"
                      : "bg-warning animate-pulse"
                  }`}
                />
                {isAvailable
                  ? backendLabel
                  : health?.status === "unavailable"
                  ? "Offline — Set GEMINI_API_KEY or start Ollama"
                  : "Connecting..."}
              </div>
            </div>
          ) : (
            <div className="space-y-5">
              <AnimatePresence initial={false}>
                {messages.map((msg) => (
                  <motion.div
                    key={msg.id}
                    initial={{ opacity: 0, y: 8 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{
                      duration: 0.2,
                      ease: [0.22, 1, 0.36, 1],
                    }}
                    className={`flex gap-3 ${
                      msg.role === "user" ? "justify-end" : ""
                    }`}
                  >
                    {msg.role === "assistant" && (
                      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-primary/8 text-primary mt-0.5">
                        <Bot className="h-3.5 w-3.5" />
                      </div>
                    )}
                    <div
                     className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-relaxed ${
                         msg.role === "user"
                           ? "bg-primary text-primary-foreground"
                           : "bg-surface-2 text-foreground border border-border"
                       }`}
                      >
                       {msg.content ? (
                        <span className="whitespace-pre-wrap break-words">
                          {msg.role === "assistant" ? formatAssistantText(msg.content) : msg.content}
                        </span>
                       ) : (
                         <span className="inline-flex items-center gap-1.5 text-muted-foreground text-xs">
                           <Loader2 className="h-3 w-3 animate-spin" />
                           Thinking...
                         </span>
                       )}
                    </div>
                    {msg.role === "user" && (
                      <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-surface-3 text-muted-foreground mt-0.5">
                        <User className="h-3.5 w-3.5" />
                      </div>
                    )}
                  </motion.div>
                ))}
              </AnimatePresence>
            </div>
          )}

          <AnimatePresence>
            {error && (
              <motion.div
                initial={{ opacity: 0, y: -4 }}
                animate={{ opacity: 1, y: 0 }}
                exit={{ opacity: 0 }}
                className="mt-4 flex items-center gap-2 rounded-xl border border-destructive/20 bg-destructive/5 px-4 py-3 text-xs text-destructive"
              >
                <AlertCircle className="h-3.5 w-3.5 shrink-0" />
                {error}
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>

      {/* Input */}
      <div className="border-t border-border bg-surface-1/80 backdrop-blur-xl px-4 py-3 sm:px-6">
        <div className="mx-auto max-w-3xl">
          <div className="flex items-center justify-between mb-2">
            <div className="flex items-center gap-3">
              <div className="flex items-center gap-1.5">
                <div
                  className={`h-1.5 w-1.5 rounded-full ${
                    isAvailable
                      ? "bg-success"
                      : health?.status === "unavailable"
                      ? "bg-destructive"
                      : "bg-warning animate-pulse"
                  }`}
                />
                <span className="text-[10px] text-muted-foreground/60">
                  {isAvailable ? backendLabel : "Offline"}
                </span>
              </div>
              {health?.rag_enabled && (
                <span className="text-[10px] text-primary/50 flex items-center gap-1">
                  <Database className="h-2.5 w-2.5" /> RAG
                </span>
              )}
            </div>
            {messages.length > 0 && (
              <button
                onClick={() => setMessages([])}
                className="flex items-center gap-1 text-[10px] text-muted-foreground/60 hover:text-muted-foreground transition-colors"
              >
                <Trash2 className="h-3 w-3" /> Clear
              </button>
            )}
          </div>

          <div className="flex items-end gap-2">
            <div className="flex-1 relative">
              <textarea
                ref={inputRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder={
                  isAvailable
                    ? "Ask about medical conditions, results, or treatments..."
                    : "Waiting for AI assistant..."
                }
                disabled={streaming || !isAvailable}
                rows={1}
                className="w-full resize-none rounded-xl border border-border bg-background px-4 py-3 text-sm placeholder:text-muted-foreground/50 focus:ring-2 focus:ring-primary/15 focus:border-primary/30 outline-none disabled:opacity-40 max-h-28 transition-colors"
                style={{ minHeight: "44px" }}
              />
            </div>
            <motion.button
              whileTap={{ scale: 0.95 }}
              onClick={() => sendMessage()}
              disabled={!input.trim() || streaming || !isAvailable}
              className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-primary text-primary-foreground disabled:opacity-30 transition-all hover:brightness-110"
            >
              {streaming ? (
                <Loader2 className="h-4 w-4 animate-spin" />
              ) : (
                <Send className="h-4 w-4" />
              )}
            </motion.button>
          </div>

          <p className="mt-2 text-center text-[10px] text-muted-foreground/40">
            RAG-powered medical assistant. For education only — not a substitute for professional medical advice.
          </p>
        </div>
      </div>
    </div>
  );
}

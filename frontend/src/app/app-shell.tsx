import { FileText, Menu, MessageSquarePlus, Sparkles, X } from "lucide-react";
import { useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";

import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { cn } from "@/lib/utils";

import { useChat } from "@/features/chat/chat-provider";
import { ConversationList } from "@/features/conversations/components/conversation-list";

import { ThemeToggle } from "./theme";

const NAV_ITEMS = [
  { to: "/", label: "Chat", icon: MessageSquarePlus, end: true },
  { to: "/documents", label: "Documents", icon: FileText, end: false },
];

const TITLES: Record<string, string> = {
  "/": "Chat",
  "/documents": "Documents",
};

function Brand({ onClick }: { onClick?: () => void }) {
  return (
    <Link to="/" className="flex items-center gap-2" onClick={onClick}>
      <span className="flex size-7 items-center justify-center rounded-lg bg-primary text-primary-foreground">
        <Sparkles className="size-4" />
      </span>
      <span className="text-sm font-semibold tracking-tight">DocuMind AI</span>
    </Link>
  );
}

export function AppShell() {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();
  const { newChat } = useChat();

  const title = TITLES[location.pathname] ?? "DocuMind AI";

  const sidebar = (
    <div className="flex h-full flex-col gap-3 p-3">
      <div className="flex items-center justify-between px-1">
        <Brand onClick={() => setSidebarOpen(false)} />
        <Button
          variant="ghost"
          size="icon"
          className="lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-label="Close menu"
        >
          <X />
        </Button>
      </div>

      <Button
        variant="secondary"
        className="justify-start"
        onClick={() => {
          newChat();
          setSidebarOpen(false);
          navigate("/");
        }}
      >
        <MessageSquarePlus /> New chat
      </Button>

      <nav className="space-y-0.5">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              onClick={() => setSidebarOpen(false)}
              className={({ isActive }) =>
                cn(
                  "flex items-center gap-2 rounded-md px-2 py-1.5 text-sm transition-colors",
                  isActive
                    ? "bg-accent font-medium text-foreground"
                    : "text-sidebar-foreground hover:bg-accent/70",
                )
              }
            >
              <Icon className="size-4" /> {item.label}
            </NavLink>
          );
        })}
      </nav>

      <Separator />

      <div className="min-h-0 flex-1 overflow-y-auto">
        <p className="px-2 pb-1 text-[11px] font-medium uppercase tracking-wide text-muted-foreground">
          Recent
        </p>
        <ConversationList onNavigate={() => setSidebarOpen(false)} />
      </div>
    </div>
  );

  return (
    <div className="flex h-dvh overflow-hidden bg-background">
      <aside className="hidden w-64 shrink-0 border-r bg-sidebar lg:block">{sidebar}</aside>

      {sidebarOpen && (
        <div className="fixed inset-0 z-40 lg:hidden">
          <button
            type="button"
            aria-label="Close menu"
            className="absolute inset-0 bg-slate-950/50 backdrop-blur-sm"
            onClick={() => setSidebarOpen(false)}
          />
          <div className="absolute inset-y-0 left-0 w-72 border-r bg-sidebar shadow-2xl">
            {sidebar}
          </div>
        </div>
      )}

      <div className="flex min-w-0 flex-1 flex-col">
        <header className="flex h-14 shrink-0 items-center justify-between border-b px-3 sm:px-4">
          <div className="flex items-center gap-2">
            <Button
              variant="ghost"
              size="icon"
              className="lg:hidden"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open menu"
            >
              <Menu />
            </Button>
            <h2 className="text-sm font-medium">{title}</h2>
          </div>
          <div className="flex items-center gap-1">
            <ThemeToggle />
          </div>
        </header>

        <main className="min-h-0 flex-1 overflow-hidden">
          <Outlet />
        </main>
      </div>
    </div>
  );
}

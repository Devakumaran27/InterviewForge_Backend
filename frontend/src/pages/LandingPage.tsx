import { ArrowRight, Cpu, Layers, Mic, ShieldCheck, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";
import { Badge } from "@/components/ui/Badge";
import { Button } from "@/components/ui/Button";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import { appEnv } from "@/config/env";

const MODES = [
  {
    title: "Text-to-Text",
    desc: "Focused written technical rounds with adaptive follow-ups.",
    icon: Layers,
  },
  {
    title: "Voice-to-Text",
    desc: "Continuous microphone capture with live partial transcripts.",
    icon: Mic,
  },
  {
    title: "Voice-to-Voice",
    desc: "Spoken interviewer prompts paired with real-time voice answers.",
    icon: Sparkles,
  },
];

const TECH_STACK = ["RAG + pgvector", "LangGraph Checkpointing", "LangChain", "FastMCP (6 Tools)"];

function LandingHero() {
  return (
    <section className="glass-card space-y-6 rounded-3xl p-8 text-center lg:p-12">
      <Badge tone="primary">RAG-Enhanced Agentic Adaptive Simulator</Badge>
      <h1 className="mx-auto max-w-3xl text-3xl font-extrabold tracking-tight text-[var(--text-primary)] sm:text-5xl">
        Adaptive Technical Interviews Grounded in Real Engineering Rubrics
      </h1>
      <p className="mx-auto max-w-2xl text-base text-[var(--text-secondary)]">
        Experience structured multi-round interviews with adaptive difficulty, transparent follow-up
        explanations, and candidate-safe competency reports.
      </p>
      <div className="flex flex-wrap justify-center gap-3">
        <Link to="/access">
          <Button size="lg">
            Get Started <ArrowRight className="h-4 w-4" />
          </Button>
        </Link>
        <Link to="/dashboard">
          <Button variant="secondary" size="lg">
            Open Command Center
          </Button>
        </Link>
      </div>
      <div className="flex flex-wrap justify-center gap-2 pt-2">
        {TECH_STACK.map((t) => (
          <Badge key={t} tone="neutral">
            <Cpu className="h-3 w-3" /> {t}
          </Badge>
        ))}
      </div>
    </section>
  );
}

export function LandingPage() {
  return (
    <div className="min-h-screen bg-[var(--bg)] px-4 py-10 lg:px-8">
      <div className="mx-auto max-w-6xl space-y-12">
        <header className="flex items-center justify-between">
          <div className="flex items-center gap-2.5">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--primary)] text-white">
              <Sparkles className="h-5 w-5" />
            </span>
            <span className="text-xl font-bold text-[var(--text-primary)]">InterviewForge AI</span>
          </div>
          <div className="flex items-center gap-2">
            {appEnv.VITE_ENABLE_MOCKS && <Badge tone="warning">Offline Demo Mode</Badge>}
            <Link to="/access">
              <Button variant="secondary" size="sm">
                Interview Access
              </Button>
            </Link>
          </div>
        </header>
        <LandingHero />
        <section className="grid gap-5 md:grid-cols-3">
          {MODES.map(({ title, desc, icon: Icon }) => (
            <Card key={title} className="space-y-2">
              <span className="inline-flex h-10 w-10 items-center justify-center rounded-xl bg-[var(--primary)]/10 text-[var(--primary)]">
                <Icon className="h-5 w-5" />
              </span>
              <CardTitle>{title}</CardTitle>
              <CardDescription>{desc}</CardDescription>
            </Card>
          ))}
        </section>
        <footer className="flex items-center justify-center gap-2 text-xs text-[var(--text-secondary)]">
          <ShieldCheck className="h-4 w-4 text-[var(--success)]" />
          Session-scoped bearer authentication. All AI evaluation runs in the backend.
        </footer>
      </div>
    </div>
  );
}

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Badge } from "@/components/ui/Badge";
import { Card, CardDescription, CardTitle } from "@/components/ui/Card";
import type { CandidateTurnProjection, CompetencyBreakdownItem } from "@/types/interview";

interface ScoreDonutProps {
  overallScore: number;
}

export function ScoreDonutChart({ overallScore }: ScoreDonutProps) {
  const clamped = Math.max(0, Math.min(100, overallScore));
  const data = [
    { name: "Score", value: clamped },
    { name: "Remaining", value: Math.max(0, 100 - clamped) },
  ];
  return (
    <Card className="flex flex-col items-center justify-center">
      <CardTitle className="mb-1 self-start">Overall Score</CardTitle>
      <CardDescription className="mb-3 self-start">Rubric-weighted session score</CardDescription>
      <div className="relative h-44 w-44">
        <ResponsiveContainer width="100%" height="100%">
          <PieChart>
            <Pie
              data={data}
              innerRadius={56}
              outerRadius={74}
              dataKey="value"
              startAngle={90}
              endAngle={-270}
              isAnimationActive={false}
            >
              <Cell fill="var(--primary)" />
              <Cell fill="var(--border)" />
            </Pie>
          </PieChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-2xl font-bold text-[var(--text-primary)]">
            {clamped.toFixed(1)}
          </span>
          <span className="text-xs text-[var(--text-secondary)]">/ 100</span>
        </div>
      </div>
    </Card>
  );
}

interface CompetencyBarProps {
  items: CompetencyBreakdownItem[];
}

export function CompetencyBarChart({ items }: CompetencyBarProps) {
  const assessed = items.filter((i) => i.assessed !== false && i.average_score !== null);
  const unassessed = items.filter((i) => i.assessed === false || i.average_score === null);
  const chartData = assessed.map((i) => ({
    name: i.skill || i.competency_id || "Skill",
    score: Number(i.average_score),
  }));

  return (
    <Card className="space-y-4">
      <div>
        <CardTitle>Competency Breakdown</CardTitle>
        <CardDescription>
          Assessed competencies (unassessed skills are never scored as 0)
        </CardDescription>
      </div>
      {chartData.length > 0 ? (
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} layout="vertical" margin={{ left: 16, right: 16 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis type="number" domain={[0, 100]} stroke="var(--text-secondary)" fontSize={12} />
              <YAxis
                type="category"
                dataKey="name"
                width={140}
                stroke="var(--text-secondary)"
                fontSize={12}
              />
              <Tooltip />
              <Bar
                dataKey="score"
                fill="var(--accent)"
                radius={[0, 6, 6, 0]}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      ) : (
        <p className="text-sm text-[var(--text-secondary)]">No competencies assessed yet.</p>
      )}
      {unassessed.length > 0 && (
        <div className="flex flex-wrap gap-2 pt-1">
          {unassessed.map((u, idx) => (
            <Badge key={idx} tone="neutral">
              {u.skill || u.competency_id || "Competency"}: Not assessed
            </Badge>
          ))}
        </div>
      )}
    </Card>
  );
}

export function DifficultyProgressionCard({ turns }: { turns: CandidateTurnProjection[] }) {
  const scored = turns.filter((t) => t.consumed_scored_round);
  if (scored.length === 0) return null;
  return (
    <Card className="space-y-3">
      <CardTitle>Difficulty Progression</CardTitle>
      <CardDescription>Adaptive difficulty path across scored rounds</CardDescription>
      <div className="flex flex-wrap gap-2">
        {scored.map((t) => (
          <Badge key={`${t.question_id}-${t.round_number}`} tone="primary">
            R{t.round_number}: {t.difficulty}
          </Badge>
        ))}
      </div>
    </Card>
  );
}

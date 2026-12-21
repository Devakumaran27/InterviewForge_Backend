import { MOCK_REPORT_COMPLETED } from "@/mocks/fixtures/interviewFixtures";

function escapePdfText(text: string): string {
  return text.replace(/\\/g, "\\\\").replace(/\(/g, "\\(").replace(/\)/g, "\\)");
}

function buildContentStream(interviewId: string): string {
  const lines = [
    "InterviewForge AI - Assessment Report (OFFLINE DEMO DATA)",
    `Interview ID: ${interviewId}`,
    `Target Role: ${MOCK_REPORT_COMPLETED.target_role ?? "Technical Role"}`,
    `Overall Score: ${MOCK_REPORT_COMPLETED.overall_score.toFixed(1)} / 100`,
    `Completed Rounds: ${MOCK_REPORT_COMPLETED.completed_scored_rounds} / 8`,
    "Competency Breakdown:",
    ...MOCK_REPORT_COMPLETED.competency_breakdown.map((c) => {
      const score =
        c.assessed === false || c.average_score === null
          ? "Not assessed"
          : `${c.average_score.toFixed(1)}/100`;
      return `  - ${c.skill ?? "Skill"}: ${score}`;
    }),
    "Note: Generated locally by MSW offline demo handler.",
  ];
  const ops = ["BT", "/F1 12 Tf", "50 760 Td", "18 TL"];
  for (const line of lines) {
    ops.push(`(${escapePdfText(line)}) Tj T*`);
  }
  ops.push("ET");
  return ops.join("\n");
}

export function buildMockAssessmentPdfBytes(interviewId: string): Uint8Array {
  const stream = buildContentStream(interviewId);
  const objects = [
    "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
    "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
    "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Contents 5 0 R /Resources << /Font << /F1 4 0 R >> >> >>\nendobj\n",
    "4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    `5 0 obj\n<< /Length ${stream.length} >>\nstream\n${stream}\nendstream\nendobj\n`,
  ];
  const header = "%PDF-1.4\n";
  const offsets: number[] = [];
  let body = header;
  for (const obj of objects) {
    offsets.push(body.length);
    body += obj;
  }
  const xrefStart = body.length;
  const xrefRows = offsets.map((o) => `${String(o).padStart(10, "0")} 00000 n \n`).join("");
  const pdf = `${body}xref\n0 ${objects.length + 1}\n0000000000 65535 f \n${xrefRows}trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xrefStart}\n%%EOF\n`;
  return new TextEncoder().encode(pdf);
}

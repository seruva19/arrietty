import type { FieldSpec } from "./studio-types";
import { fieldIssue } from "./studio-field-validation";

type Yue2RankSummaryProps = {
  fields: FieldSpec[];
  params: Record<string, unknown>;
};

function resolvedValue(fields: FieldSpec[], params: Record<string, unknown>, key: string): unknown {
  return params[key] ?? fields.find((field) => field.key === key)?.default;
}

function rankText(fields: FieldSpec[], params: Record<string, unknown>, key: string): string {
  const field = fields.find((item) => item.key === key);
  const value = resolvedValue(fields, params, key);
  if (value === undefined || value === null) return "unavailable";
  if (typeof value !== "number" && !(typeof value === "string" && /^[+-]?\d+$/.test(value.trim()))) return "invalid";
  const rank = Number(value);
  if (!Number.isSafeInteger(rank) || rank < 1 || (field && fieldIssue(field, value))) return "invalid";
  return String(rank);
}

export function Yue2RankSummary({ fields, params }: Yue2RankSummaryProps) {
  const objective = resolvedValue(fields, params, "objective");
  let text: string;
  if (objective === "paired") {
    text = `Paired: AR rank ${rankText(fields, params, "ar_rank")} · NAR rank ${rankText(fields, params, "nar_rank")}. Branch alpha and targets also replace generic alpha and targets; the generic LoRA Adapter rank is not used.`;
  } else if (objective === "semantic" || objective === "acoustic" || objective === "joint") {
    const label = objective === "semantic" ? "Semantic (AR)" : objective === "acoustic" ? "Acoustic (NAR)" : "Joint (shared adapter)";
    text = `${label}: LoRA Adapter rank/alpha and generic targets apply. AR/NAR rank/alpha/target fields affect paired stages only (still validated).`;
  } else {
    text = "Choose a valid Training Mode to determine the effective adapter ranks.";
  }
  return (
    <div className="node-summary yue2-rank-summary" role="status">
      <strong>Effective adapter ranks</strong>
      <div>{text}</div>
    </div>
  );
}

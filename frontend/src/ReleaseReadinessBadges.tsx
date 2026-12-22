import type { ReleaseReadiness } from "./studio-types";

type ReleaseReadinessBadgesProps = {
  readiness: ReleaseReadiness;
  compact?: boolean;
};

export function ReleaseReadinessBadges({ readiness, compact = false }: ReleaseReadinessBadgesProps) {
  const supportLabel = readiness.support === "implemented" ? "Implemented" : readiness.support === "limited" ? "Limited" : "Experimental";
  const licenseDescription = {
    standard: "declared license",
    non_commercial: "non-commercial license",
    conditional: "conditional license",
  }[readiness.license_status];
  const licenseLabel = compact
    ? { standard: "Declared", non_commercial: "NC", conditional: "Conditional" }[readiness.license_status]
    : { standard: "Declared license", non_commercial: "Non-commercial", conditional: "Conditional license" }[readiness.license_status];
  const showSeparateNC = readiness.non_commercial && readiness.license_status !== "non_commercial";
  const accessibleParts = [`${supportLabel.toLowerCase()} support`, licenseDescription];
  if (showSeparateNC) accessibleParts.push("non-commercial terms");
  if (readiness.gated) accessibleParts.push("gated access");
  const notes = [...new Set([readiness.note, readiness.terms, readiness.license_note]
    .map((text) => text?.trim()).filter((text): text is string => Boolean(text)))];
  accessibleParts.push(...notes);
  const title = notes.join(" — ");
  return (
    <span
      className={`release-badges ${compact ? "release-badges--compact" : ""}`}
      role="group"
      aria-label={`Backend support, license, and access: ${accessibleParts.join(", ")}`}
      title={title || undefined}
    >
      <span className={`release-badge support-${readiness.support}`}>{supportLabel}</span>
      <span className="release-badge release-badge--terms">{licenseLabel}</span>
      {showSeparateNC ? <span className="release-badge release-badge--terms">{compact ? "NC" : "Non-commercial"}</span> : null}
      {readiness.gated ? <span className="release-badge release-badge--terms">{compact ? "Gated" : "Gated access"}</span> : null}
      {!compact && notes.map((text) => (
        <span key={text} className={text === readiness.note ? "release-readiness-note" : "release-readiness-terms"}>{text}</span>
      ))}
    </span>
  );
}

import type { ReactNode } from "react";
import markDark from "./assets/arrietty-mark-dark.png";
import markLight from "./assets/arrietty-mark-light.png";

type ArriettyBrandMarkProps = {
  onClick?: () => void;
  href?: string;
  title?: string;
  subtitle?: string;
  compact?: boolean;
  className?: string;
  trailing?: ReactNode;
};

export function ArriettyBrandEmblem({ size = 28 }: { size?: number }) {
  return (
    <span className="app-brand-emblem-wrap" style={{ width: size, height: size }} aria-hidden="true">
      <img
        className="app-brand-emblem app-brand-emblem--dark"
        src={markDark}
        alt=""
        width={size}
        height={size}
        decoding="async"
      />
      <img
        className="app-brand-emblem app-brand-emblem--light"
        src={markLight}
        alt=""
        width={size}
        height={size}
        decoding="async"
      />
    </span>
  );
}

export function ArriettyBrandMark({
  onClick,
  href,
  title = "Open Arrietty Model Hub",
  subtitle = "ACOUSTIC LAB",
  compact = false,
  className = "",
  trailing,
}: ArriettyBrandMarkProps) {
  const content = (
    <>
      <ArriettyBrandEmblem size={compact ? 24 : 28} />
      <span className="app-brand-copy">
        <span className="app-brand-wordmark">Arrietty</span>
        {!compact && subtitle ? <span className="app-brand-subtitle">{subtitle}</span> : null}
      </span>
      {trailing}
    </>
  );

  const classes = ["app-brand", compact ? "app-brand--compact" : "", className].filter(Boolean).join(" ");

  if (href) {
    return (
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className={classes}
        title={title}
        aria-label={title}
      >
        {content}
      </a>
    );
  }

  if (onClick) {
    return (
      <button type="button" className={classes} onClick={onClick} title={title} aria-label={title}>
        {content}
      </button>
    );
  }

  return <div className={classes}>{content}</div>;
}

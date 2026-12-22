import type { ThemeName } from "./studio-ui";

export function ChevronIcon({ className }: { className: string }) {
  return (
    <svg className={className} width="14" height="14" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M4 6l4 4 4-4" stroke="currentColor" strokeWidth="1.75" fill="none" strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function CloseIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor"
      strokeWidth="1.75" strokeLinecap="round" aria-hidden="true" focusable="false">
      <path d="M3.5 3.5l9 9m0-9-9 9" />
    </svg>
  );
}

export function ThemeIcon({ theme }: { theme: ThemeName }) {
  if (theme === "paper") {
    return (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <circle cx="10" cy="10" r="3.2" />
        <path d="M10 1.8v3.1M10 15.1v3.1M18.2 10h-3.1M4.9 10H1.8M15.7 4.3l-2.2 2.2M6.5 13.5l-2.2 2.2M15.7 15.7l-2.2-2.2M6.5 6.5 4.3 4.3" />
      </svg>
    );
  }
  if (theme === "moss") {
    return (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M15.8 3.7c-4.1.3-7 2-8.8 5.1-1.2 2-1.7 4.2-1.7 6.2 2-.1 4.1-.7 6-1.9 2.9-1.8 4.6-4.7 4.8-8.7-.8.6-1.5 1.2-2.2 2-1.7 1.8-2.8 3.8-3.3 6.1" />
      </svg>
    );
  }
  if (theme === "dusk") {
    return (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="m10 2.4 1.1 4.1 3.8-1.9-1.9 3.8 4.1 1.1-4.1 1.1 1.9 3.8-3.8-1.9-1.1 4.1-1.1-4.1-3.8 1.9L7 10.6 2.9 9.5 7 8.4 5.1 4.6l3.8 1.9Z" />
      </svg>
    );
  }
  if (theme === "ocean") {
    return (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M2.3 7.2c2.1 0 2.1-1.5 4.2-1.5s2.1 1.5 4.2 1.5 2.1-1.5 4.2-1.5 2.1 1.5 2.8 1.5M2.3 11c2.1 0 2.1-1.5 4.2-1.5s2.1 1.5 4.2 1.5 2.1-1.5 4.2-1.5 2.1 1.5 2.8 1.5M2.3 14.8c2.1 0 2.1-1.5 4.2-1.5s2.1 1.5 4.2 1.5 2.1-1.5 4.2-1.5 2.1 1.5 2.8 1.5" />
      </svg>
    );
  }
  if (theme === "ember") {
    return (
      <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
        <path d="M10.7 2.4c.5 3-2.6 4.5-2 7 .8-1 1.8-1.6 2.9-2.2 1.8 1.6 3 3.3 2.7 5.5-.3 2.7-2.2 4.5-4.7 4.5-2.6 0-4.5-1.9-4.5-4.6 0-3.7 3.4-5.8 5.6-10.2Z" />
      </svg>
    );
  }
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M12.8 2.4a7.3 7.3 0 1 0 4.8 12.8A8 8 0 1 1 12.8 2.4Z" />
    </svg>
  );
}

export function PinIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M6.5 4.6h7" />
      <path d="M8 4.6v4.4l-2.4 2.4h8.8L12 9V4.6" />
      <path d="M10 11.4v6.2" />
    </svg>
  );
}

export function LibraryIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="2.5" y="4" width="4" height="12" rx="1.2" />
      <rect x="8" y="4" width="4" height="12" rx="1.2" />
      <rect x="13.5" y="4" width="4" height="12" rx="1.2" />
    </svg>
  );
}

export function HubIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.65} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="10" cy="10" r="7.4" />
      <polygon points="13.2,6.8 11.2,11.2 6.8,13.2 8.8,8.8" />
    </svg>
  );
}

export function NodeLibraryIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="3" width="5.5" height="5.5" rx="1" />
      <rect x="11.5" y="3" width="5.5" height="5.5" rx="1" />
      <rect x="3" y="11.5" width="5.5" height="5.5" rx="1" />
      <rect x="11.5" y="11.5" width="5.5" height="5.5" rx="1" />
    </svg>
  );
}

export function InspectorIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3.5" y="2.5" width="13" height="15" rx="1.5" />
      <path d="M6.5 6.5h7M6.5 10h7M6.5 13.5h4" />
    </svg>
  );
}

export function VersionsIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M5 4.2h9.2a1.3 1.3 0 0 1 1.3 1.3v8.8a1.3 1.3 0 0 1-1.3 1.3H5a1.3 1.3 0 0 1-1.3-1.3V5.5A1.3 1.3 0 0 1 5 4.2Z" />
      <path d="M6.7 1.9h8.1a2.8 2.8 0 0 1 2.8 2.8v8.1M6.4 8h6.4M6.4 11.6h4.3" />
    </svg>
  );
}

export function WorkflowIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="2.5" y="3" width="6" height="5" rx="1.2" />
      <rect x="11.5" y="3" width="6" height="5" rx="1.2" />
      <rect x="7" y="12" width="6" height="5" rx="1.2" />
      <path d="M8.5 5.5h3M10 8v4" />
    </svg>
  );
}

export function ToolbarIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M3 5.5h14M3 10h14M3 14.5h14" />
      <circle cx="7" cy="5.5" r="1.5" />
      <circle cx="13" cy="10" r="1.5" />
      <circle cx="8.5" cy="14.5" r="1.5" />
    </svg>
  );
}

export function RunsIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M2.5 11h3l1.7-4 2.7 8 2.2-5h5.4" />
    </svg>
  );
}

export function SaveIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 3.5h9.6l2.4 2.4v10.6H4z" />
      <path d="M6.2 3.5v4.4h7.2V3.5" />
      <path d="M7 13h6" />
    </svg>
  );
}

export function ValidateIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M10 2.6 16.2 5v5.6c0 3.2-2.1 5.6-6.2 6.8-4.1-1.2-6.2-3.6-6.2-6.8V5Z" />
      <path d="m7.2 10 1.8 1.9 3.8-4.1" />
    </svg>
  );
}

export function AlignIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M4 4.5h3.8M4 10h7.2M4 15.5h11.8" />
      <path d="M13.5 3.5v13" />
    </svg>
  );
}

export function FitIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M7.5 3.5H3.5v4M12.5 3.5h4v4M16.5 12.5v4h-4M7.5 16.5h-4v-4" />
    </svg>
  );
}

export function PlayIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <path d="M6.2 4.5 15 10l-8.8 5.5Z" />
    </svg>
  );
}

export function StopIcon() {
  return (
    <svg viewBox="0 0 20 20" aria-hidden="true">
      <rect x="5.2" y="5.2" width="9.6" height="9.6" rx="1.2" />
    </svg>
  );
}

export function PlusIcon() {
  return (
    <svg viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth={1.7} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M10 5.6v8.8M5.6 10h8.8" />
    </svg>
  );
}

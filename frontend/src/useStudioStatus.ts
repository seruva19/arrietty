import { useCallback, useState } from "react";
import type { PushStatus, StatusEntry } from "./studio-types";

export function useStudioStatus(initialMessage: string) {
  const [statusMessage, setStatusMessage] = useState(initialMessage);
  const [statusFeed, setStatusFeed] = useState<StatusEntry[]>([]);
  const [errorToast, setErrorToast] = useState<StatusEntry | null>(null);
  const pushStatus = useCallback<PushStatus>((message, level = "info", meta) => {
    const text = String(message || "").trim();
    if (!text) return;
    const entry: StatusEntry = {
      id: `${Date.now()}-${Math.random().toString(16).slice(2)}`,
      level,
      message: text,
      timestamp: meta?.timestamp || new Date().toISOString(),
      source: meta?.source,
      runId: meta?.runId ?? null,
      kind: meta?.kind ?? null,
      payload: meta?.payload,
    };
    setStatusMessage(text);
    if (level === "error") setErrorToast(entry);
    else if (level === "success") setErrorToast(null);
    setStatusFeed((current) => {
      const deduped = current.filter((item) => !(
        item.message === entry.message &&
        item.level === entry.level &&
        item.source === entry.source &&
        item.runId === entry.runId &&
        item.kind === entry.kind
      ));
      return [entry, ...deduped].slice(0, 30);
    });
  }, []);
  const dismissErrorToast = useCallback(() => setErrorToast(null), []);
  return { statusMessage, statusFeed, errorToast, dismissErrorToast, pushStatus };
}

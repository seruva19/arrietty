import { useEffect, useRef, useState } from "react";
import { dawSyncController, type DawSyncState } from "./dawSync";

export function DawSyncPopover() {
  const [open, setOpen] = useState(false);
  const [state, setState] = useState<DawSyncState>(() => dawSyncController.getState());
  const [listenPort, setListenPort] = useState("9000");
  const [targetPort, setTargetPort] = useState("9001");
  const [busy, setBusy] = useState(false);
  const rootRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => dawSyncController.subscribe(setState), []);

  useEffect(() => {
    if (!open) return;
    void dawSyncController.refreshOscStatus().then((status) => {
      if (status) {
        setListenPort(String(status.listen_port));
        setTargetPort(String(status.target_port));
      }
    });
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const handlePointerDown = (event: PointerEvent) => {
      if (rootRef.current && !rootRef.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setOpen(false);
    };
    window.addEventListener("pointerdown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [open]);

  const oscEnabled = Boolean(state.oscStatus?.enabled);
  const anyConnected = oscEnabled || state.midiConnected;
  const chipTone = state.midiLearnTarget ? "warning" : anyConnected ? "ready" : "idle";

  const toggleOsc = async () => {
    setBusy(true);
    try {
      if (oscEnabled) {
        await dawSyncController.disableOsc();
      } else {
        const lp = Number.parseInt(listenPort, 10);
        const tp = Number.parseInt(targetPort, 10);
        await dawSyncController.enableOsc(
          Number.isFinite(lp) ? lp : 9000,
          Number.isFinite(tp) ? tp : 9001,
        );
      }
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="preflight-root daw-sync-root" ref={rootRef}>
      <button
        type="button"
        className={`topbar-btn preflight-chip preflight-chip--${chipTone}`}
        aria-expanded={open}
        aria-haspopup="dialog"
        aria-label="DAW Sync (OSC and WebMIDI)"
        title="Local 127.0.0.1 OSC bridge and offline WebMIDI Clock / CC sync"
        onClick={() => setOpen((prev) => !prev)}
      >
        <span className={`preflight-chip-dot preflight-chip-dot--${chipTone}`} aria-hidden="true" />
        <span className="topbar-btn-label">
          {state.midiLearnTarget
            ? "MIDI Learn…"
            : anyConnected
              ? `DAW · ${Math.round(state.bpm)} BPM`
              : "DAW Sync"}
        </span>
      </button>

      {open ? (
        <div className="preflight-popover daw-sync-popover" role="dialog" aria-label="DAW Sync (OSC / WebMIDI)">
          <div className="preflight-popover-head">
            <div>
              <div className="preflight-popover-title">DAW Sync (OSC / WebMIDI)</div>
              <div className="preflight-popover-digest">
                127.0.0.1 UDP · {Math.round(state.bpm)} BPM · {state.transport}
              </div>
            </div>
            <div className="preflight-popover-head-actions">
              <button type="button" className="preflight-mini-btn" onClick={() => setOpen(false)} aria-label="Close DAW Sync">
                ×
              </button>
            </div>
          </div>

          <div className="daw-sync-section">
            <div className="preflight-section-label">Local OSC Bridge (127.0.0.1 UDP)</div>
            <div className="daw-sync-port-row">
              <label>
                <span>Listen</span>
                <input
                  type="number"
                  min={0}
                  max={65535}
                  value={listenPort}
                  disabled={oscEnabled}
                  aria-label="OSC listen port"
                  onChange={(e) => setListenPort(e.target.value)}
                />
              </label>
              <label>
                <span>Target</span>
                <input
                  type="number"
                  min={1}
                  max={65535}
                  value={targetPort}
                  disabled={oscEnabled}
                  aria-label="OSC target port"
                  onChange={(e) => setTargetPort(e.target.value)}
                />
              </label>
            </div>
            <div className="daw-sync-btn-row">
              <button
                type="button"
                className={`preflight-btn ${oscEnabled ? "" : "preflight-btn--primary"}`}
                disabled={busy}
                onClick={() => void toggleOsc()}
              >
                {oscEnabled ? "Disable OSC Sync" : "Enable OSC Sync"}
              </button>
              <button
                type="button"
                className="preflight-mini-btn"
                disabled={!oscEnabled}
                onClick={() => void dawSyncController.sendOsc("/play", [1])}
              >
                Play
              </button>
              <button
                type="button"
                className="preflight-mini-btn"
                disabled={!oscEnabled}
                onClick={() => void dawSyncController.sendOsc("/stop", [1])}
              >
                Stop
              </button>
              <button
                type="button"
                className="preflight-mini-btn"
                disabled={!oscEnabled}
                onClick={() => void dawSyncController.sendOsc("/tempo/raw", [state.bpm])}
              >
                Send BPM
              </button>
            </div>
            {state.oscStatus ? (
              <div className="preflight-check-detail">
                {oscEnabled
                  ? `Active on 127.0.0.1:${state.oscStatus.listen_port} → :${state.oscStatus.target_port} (rx ${state.oscStatus.received_count} / tx ${state.oscStatus.sent_count})`
                  : "Disabled by default (zero background sockets until enabled)."}
              </div>
            ) : null}
            {state.oscError ? (
              <div className="preflight-alert preflight-alert--error" role="alert">{state.oscError}</div>
            ) : null}
          </div>

          <div className="daw-sync-section">
            <div className="preflight-section-label">WebMIDI Clock &amp; CC (Offline)</div>
            <div className="daw-sync-port-row">
              <label>
                <span>BPM</span>
                <input
                  type="number"
                  min={20}
                  max={300}
                  step={0.5}
                  value={state.bpm}
                  aria-label="DAW Sync BPM"
                  onChange={(e) => dawSyncController.setBpm(Number(e.target.value))}
                />
              </label>
              <label className="daw-sync-check">
                <input
                  type="checkbox"
                  checked={state.sendClock}
                  onChange={(e) => dawSyncController.setSendClock(e.target.checked)}
                />
                <span>Send 24 PPQN Clock</span>
              </label>
            </div>

            {!state.midiConnected ? (
              <button
                type="button"
                className="preflight-btn"
                disabled={!state.midiSupported}
                onClick={() => void dawSyncController.connectWebMidi()}
              >
                {state.midiSupported ? "Connect WebMIDI" : "WebMIDI unavailable"}
              </button>
            ) : (
              <div className="daw-sync-midi-ports">
                <label>
                  <span>MIDI In</span>
                  <select
                    aria-label="MIDI input port"
                    value={state.selectedInputId}
                    onChange={(e) => dawSyncController.selectInput(e.target.value)}
                  >
                    <option value="">None</option>
                    {state.midiInputs.map((port) => (
                      <option key={port.id} value={port.id}>{port.name}</option>
                    ))}
                  </select>
                </label>
                <label>
                  <span>MIDI Out</span>
                  <select
                    aria-label="MIDI output port"
                    value={state.selectedOutputId}
                    onChange={(e) => dawSyncController.selectOutput(e.target.value)}
                  >
                    <option value="">None</option>
                    {state.midiOutputs.map((port) => (
                      <option key={port.id} value={port.id}>{port.name}</option>
                    ))}
                  </select>
                </label>
                <div className="daw-sync-btn-row">
                  <button type="button" className="preflight-mini-btn" onClick={() => dawSyncController.sendMidiTransport("start", 0)}>
                    MIDI Start
                  </button>
                  <button type="button" className="preflight-mini-btn" onClick={() => dawSyncController.sendMidiTransport("stop")}>
                    MIDI Stop
                  </button>
                </div>
              </div>
            )}

            {state.midiLearnTarget ? (
              <div className="preflight-alert preflight-alert--ok" role="status">
                Listening for MIDI CC for <strong>{state.midiLearnTarget.label}</strong>…{" "}
                <button type="button" className="preflight-mini-btn" onClick={() => dawSyncController.cancelMidiLearn()}>
                  Cancel
                </button>
              </div>
            ) : null}

            {state.lastCcEvent ? (
              <div className="preflight-check-detail">
                Last CC: ch {state.lastCcEvent.channel} · CC {state.lastCcEvent.cc} = {state.lastCcEvent.value} (scale {state.lastCcEvent.steeringScale.toFixed(2)})
              </div>
            ) : null}

            {state.midiError ? (
              <div className="preflight-alert preflight-alert--error" role="alert">{state.midiError}</div>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}

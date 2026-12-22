import React from "react";
import ReactDOM from "react-dom/client";
import "@fontsource/instrument-serif/latin-400.css";
import "@fontsource/plus-jakarta-sans/latin-400.css";
import "@fontsource/plus-jakarta-sans/latin-500.css";
import "@fontsource/plus-jakarta-sans/latin-600.css";
import "@fontsource/plus-jakarta-sans/latin-700.css";
import "@fontsource/jetbrains-mono/latin-400.css";
import "@fontsource/jetbrains-mono/latin-500.css";
import "@xyflow/react/dist/style.css";
import { App } from "./App";
import "./styles.css";

type CrashState = {
  hasError: boolean;
  message: string;
  stack?: string;
};

class CrashBoundary extends React.Component<React.PropsWithChildren, CrashState> {
  constructor(props: React.PropsWithChildren) {
    super(props);
    this.state = {
      hasError: false,
      message: "",
    };
  }

  static getDerivedStateFromError(error: unknown): CrashState {
    if (error instanceof Error) {
      return { hasError: true, message: error.message, stack: error.stack };
    }
    return { hasError: true, message: String(error) };
  }

  override componentDidCatch(error: unknown): void {
    console.error("Arrietty frontend crash", error);
  }

  override render(): React.ReactNode {
    if (this.state.hasError) {
      return (
        <div className="crash-shell">
          <div className="crash-card">
            <h1>Frontend Crash</h1>
            <p>{this.state.message}</p>
            {this.state.stack ? <pre>{this.state.stack}</pre> : null}
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

window.addEventListener("error", (event) => {
  console.error("Window error", event.error || event.message);
});

window.addEventListener("unhandledrejection", (event) => {
  console.error("Unhandled rejection", event.reason);
});

ReactDOM.createRoot(document.getElementById("root") as HTMLElement).render(
  <React.StrictMode>
    <CrashBoundary>
      <App />
    </CrashBoundary>
  </React.StrictMode>,
);

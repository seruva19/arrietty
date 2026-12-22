import { describe, expect, it } from "vitest";
import { VITE_API_PROXY_CHANGE_ORIGIN } from "./studio-proxy";

describe("Vite API proxy security integration", () => {
  it("preserves the browser-facing Host for the API same-origin guard", () => {
    expect(VITE_API_PROXY_CHANGE_ORIGIN).toBe(false);
  });
});

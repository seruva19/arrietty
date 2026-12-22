import { useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it } from "vitest";
import { getInitialTheme, useThemePersistence } from "./studio-effects";
import type { ThemeName } from "./studio-ui";
import { ThemeCycleButton } from "./ThemeCycleButton";

const TEST_THEME_KEY = "arrietty-test-theme";

function ThemeHarness() {
  const [theme, setTheme] = useState<ThemeName>("moss");
  useThemePersistence(theme, TEST_THEME_KEY);
  return <ThemeCycleButton theme={theme} onChange={setTheme} />;
}

afterEach(() => {
  window.localStorage.removeItem(TEST_THEME_KEY);
  delete document.body.dataset.theme;
});

describe("ThemeCycleButton", () => {
  it("cycles through all six themes, persists them, and wraps to the start", () => {
    render(<ThemeHarness />);
    const sequence: ThemeName[] = ["paper", "midnight", "dusk", "ocean", "ember", "moss"];

    for (const expected of sequence) {
      fireEvent.click(screen.getByRole("button", { name: /^Color theme:/ }));
      expect(document.body.dataset.theme).toBe(expected);
      expect(window.localStorage.getItem(TEST_THEME_KEY)).toBe(expected);
    }
  });

  it("exposes both the current and next theme without opening a list", () => {
    render(<ThemeCycleButton theme="ocean" onChange={() => undefined} />);
    const button = screen.getByRole("button", {
      name: "Color theme: Ocean. Switch to Amber",
    });

    expect(button.getAttribute("title")).toBe("Theme: Ocean. Next: Amber");
    expect(screen.queryByRole("combobox")).toBeNull();
  });

  it("restores new themes and falls back from unknown stored values", () => {
    expect(getInitialTheme(TEST_THEME_KEY)).toBe("moss");
    window.localStorage.setItem(TEST_THEME_KEY, "dusk");
    expect(getInitialTheme(TEST_THEME_KEY)).toBe("dusk");
    window.localStorage.setItem(TEST_THEME_KEY, "unknown");
    expect(getInitialTheme(TEST_THEME_KEY)).toBe("moss");
  });
});

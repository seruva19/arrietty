import { ThemeIcon } from "./studio-icons";
import { themeLabel, themeOptions, type ThemeName } from "./studio-ui";

type ThemeCycleButtonProps = {
  theme: ThemeName;
  onChange: (theme: ThemeName) => void;
};

export function nextTheme(theme: ThemeName): ThemeName {
  const currentIndex = themeOptions.findIndex((option) => option.id === theme);
  return themeOptions[(currentIndex + 1) % themeOptions.length].id;
}

export function ThemeCycleButton({ theme, onChange }: ThemeCycleButtonProps) {
  const next = nextTheme(theme);
  const currentLabel = themeLabel(theme);
  const nextLabel = themeLabel(next);

  return (
    <button
      type="button"
      className="theme-cycle-button"
      onClick={() => onChange(next)}
      title={`Theme: ${currentLabel}. Next: ${nextLabel}`}
      aria-label={`Color theme: ${currentLabel}. Switch to ${nextLabel}`}
    >
      <ThemeIcon theme={theme} />
    </button>
  );
}

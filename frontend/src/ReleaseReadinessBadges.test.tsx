import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { ReleaseReadinessBadges } from "./ReleaseReadinessBadges";
import type { ReleaseReadiness } from "./studio-types";

const readiness: ReleaseReadiness = {
  support: "limited",
  gated: true,
  non_commercial: true,
  license_status: "conditional",
  license_note: "Model terms restrict commercial use and require attribution.",
  note: "Generation requires locally provisioned weights.",
  terms: "MIT code; model terms apply separately.",
};

describe("ReleaseReadinessBadges", () => {
  it("shows repeated license terms only once", () => {
    render(<ReleaseReadinessBadges readiness={{ ...readiness, note: readiness.license_note, terms: readiness.license_note }} />);
    expect(screen.getAllByText(readiness.license_note)).toHaveLength(1);
    expect(screen.getByRole("group").title).toBe(readiness.license_note);
  });

  it("shows conditional, non-commercial, and gated badges independently in compact mode", () => {
    render(<ReleaseReadinessBadges readiness={readiness} compact />);
    expect(screen.getByText("Limited")).toBeTruthy();
    expect(screen.getByText("Conditional")).toBeTruthy();
    expect(screen.getByText("NC")).toBeTruthy();
    expect(screen.getByText("Gated")).toBeTruthy();
    expect(screen.queryByText("Terms")).toBeNull();
    const group = screen.getByRole("group");
    const label = group.getAttribute("aria-label") || "";
    expect(label).toContain("conditional license");
    expect(label).toContain("non-commercial terms");
    expect(label).toContain("gated access");
    expect(label).toContain(readiness.license_note);
    expect(label).toContain(readiness.note);
    expect(label).toContain(readiness.terms);
    expect(label).not.toMatch(/readiness|audit/i);
    expect(group.getAttribute("title")).toContain(readiness.license_note);
    expect(screen.queryByText(/GPU|Partial|Contract/)).toBeNull();
  });

  it("shows operational and legal details and all independent badges in the inspector", () => {
    render(<ReleaseReadinessBadges readiness={readiness} />);
    expect(screen.getByText("Limited")).toBeTruthy();
    expect(screen.getByText("Conditional license")).toBeTruthy();
    expect(screen.getByText("Non-commercial")).toBeTruthy();
    expect(screen.getByText("Gated access")).toBeTruthy();
    expect(screen.getByText(readiness.note)).toBeTruthy();
    expect(screen.getByText(readiness.terms!)).toBeTruthy();
    expect(screen.getByText(readiness.license_note)).toBeTruthy();
    expect(screen.getByRole("group").getAttribute("aria-label")).toContain(readiness.license_note);
    expect(screen.queryByText(/GPU|Partial|Contract/)).toBeNull();
  });

  it("does not duplicate the NC badge when non-commercial is the status", () => {
    render(<ReleaseReadinessBadges readiness={{ ...readiness, license_status: "non_commercial" }} compact />);
    expect(screen.getAllByText("NC")).toHaveLength(1);
    expect(screen.getByText("Gated")).toBeTruthy();
    expect(screen.getByRole("group").getAttribute("aria-label")).toContain("non-commercial license");
  });

  it("describes a standard declaration without claiming unrestricted or safe use", () => {
    render(<ReleaseReadinessBadges readiness={{
      ...readiness,
      gated: false,
      non_commercial: false,
      license_status: "standard",
      license_note: "The selected weights declare Apache-2.0; rights are not guaranteed.",
    }} />);
    expect(screen.getByText("Declared license")).toBeTruthy();
    expect(screen.queryByText("Gated access")).toBeNull();
    expect(screen.queryByText("Non-commercial")).toBeNull();
    const label = screen.getByRole("group").getAttribute("aria-label") || "";
    expect(label).toContain("rights are not guaranteed");
    expect(label).not.toMatch(/unrestricted|safe/i);
  });
});

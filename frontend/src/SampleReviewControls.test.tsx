import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AudioWaveform, SampleRating, audioWaveformPeaks } from "./SampleReviewControls";

function audio(channels: number[][]) {
  const arrays = channels.map((channel) => Float32Array.from(channel));
  return { length: arrays[0]?.length || 0, numberOfChannels: arrays.length, getChannelData: (index: number) => arrays[index] };
}

describe("sample review controls", () => {
  it("does not present an unavailable or failed review as saved", () => {
    const onRate = vi.fn();
    const onBest = vi.fn();
    const onRetry = vi.fn();
    render(<SampleRating state={{ rating: null, best: false, available: false, loading: false, saving: false, error: "Save could not be confirmed" }} onRate={onRate} onBest={onBest} onRetry={onRetry} />);
    expect((screen.getByRole("button", { name: "Rate 1 of 5" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Clear rating" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "Mark best" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByRole("alert").textContent).toContain("could not be confirmed");
    expect(screen.getByRole("alert").getAttribute("aria-live")).toBe("polite");
    fireEvent.click(screen.getByRole("button", { name: "Rate 1 of 5" }));
    fireEvent.click(screen.getByRole("button", { name: "Mark best" }));
    expect(onRate).not.toHaveBeenCalled();
    expect(onBest).not.toHaveBeenCalled();
    const retry = screen.getByRole("button", { name: "Reload review" });
    expect((retry as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(retry);
    expect(onRetry).toHaveBeenCalledTimes(1);
  });

  it("preserves action callbacks and pressed states", () => {
    const onRate = vi.fn();
    const onBest = vi.fn();
    const onRetry = vi.fn();
    const state = { rating: 3 as const, best: false, available: true, loading: false, saving: false, error: "" };
    const { rerender } = render(<SampleRating state={state} onRate={onRate} onBest={onBest} onRetry={onRetry} />);
    expect(screen.getByRole("status").textContent).toBe("Review ready");
    expect(screen.queryByRole("button", { name: "Reload review" })).toBeNull();
    expect(screen.getByRole("button", { name: "Rate 3 of 5" }).getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: "Rate 4 of 5" }).getAttribute("aria-pressed")).toBe("false");
    expect(screen.getByRole("button", { name: "Mark best" }).getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(screen.getByRole("button", { name: "Rate 4 of 5" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear rating" }));
    fireEvent.click(screen.getByRole("button", { name: "Mark best" }));
    expect(onRate.mock.calls).toEqual([[4], [null]]);
    expect(onBest).toHaveBeenCalledTimes(1);
    rerender(<SampleRating state={{ ...state, rating: null, best: true }} onRate={onRate} onBest={onBest} onRetry={onRetry} />);
    expect(screen.getByRole("button", { name: "Best ✓" }).getAttribute("aria-pressed")).toBe("true");
    expect((screen.getByRole("button", { name: "Clear rating" }) as HTMLButtonElement).disabled).toBe(true);
  });
});

describe("audio waveform", () => {
  it("uses absolute peaks from every channel without normalizing the clip", () => {
    const peaks = audioWaveformPeaks(audio([[0, 0, 0.1, -0.2, 0, 0, 0.3, 0.2], [0, 0, 0.4, 0.5, 0.8, -0.9, 0, 0]]), 4);
    expect(peaks[0]).toBe(0);
    expect(peaks[1]).toBeCloseTo(0.5);
    expect(peaks[2]).toBeCloseTo(0.9);
    expect(peaks[3]).toBeCloseTo(0.3);
  });

  it("handles silence, empty or shorter-than-bucket audio and non-finite samples", () => {
    expect(audioWaveformPeaks(audio([[]]), 4)).toEqual([0, 0, 0, 0]);
    expect(audioWaveformPeaks(audio([[0, 0, 0]]), 4)).toEqual([0, 0, 0, 0]);
    expect(audioWaveformPeaks(audio([[0.25]]), 4)).toEqual([0.25, 0.25, 0.25, 0.25]);
    expect(audioWaveformPeaks(audio([[NaN, Infinity, -2]]), 3)).toEqual([0, 0, 1]);
  });

  it("keeps fallback seeking bounded and disables invalid duration", () => {
    const onSeek = vi.fn();
    const { rerender } = render(<AudioWaveform label="Selected" position={0} duration={10} peaks={null} placeholder="Waveform unavailable" onSeek={onSeek} />);
    const button = screen.getByRole("button", { name: "Selected playhead" });
    expect(screen.getByText("Waveform unavailable")).toBeTruthy();
    vi.spyOn(button, "getBoundingClientRect").mockReturnValue({ left: 10, width: 100 } as DOMRect);
    fireEvent.click(button, { clientX: 60 });
    fireEvent.click(button, { clientX: 200 });
    expect(onSeek.mock.calls).toEqual([[5], [10]]);
    rerender(<AudioWaveform label="Selected" position={0} duration={Infinity} peaks={null} placeholder="Waveform unavailable" onSeek={onSeek} />);
    expect((button as HTMLButtonElement).disabled).toBe(true);
    rerender(<AudioWaveform label="Selected" position={0} duration={0} peaks={null} placeholder="Waveform unavailable" onSeek={onSeek} />);
    expect((button as HTMLButtonElement).disabled).toBe(true);
  });
});

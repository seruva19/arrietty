// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import {
  applyGpuProfileToGraph,
  backendFitsGpuProfile,
  DEFAULT_GPU_PROFILES,
  type GpuProfileResponse,
} from "./gpu-profiles";
import { filterTemplateGroups } from "./template-browser-logic";
import { TemplateBrowser } from "./TemplateBrowser";
import { RunPassport } from "./RunDetails";
import type { BackendSummary, GraphCatalog, GraphSpec, RunRecord } from "./studio-types";

const MOCK_GPU_INFO: GpuProfileResponse = {
  detected: true,
  device_name: "RTX 4070",
  vram_gb: 12.0,
  source: "nvidia-smi",
  recommended_profile: "12gb",
  profiles: DEFAULT_GPU_PROFILES,
  backend_fit: {
    acestep: {
      min_vram_gb: 8,
      cpu_only: false,
      low_vram_capable: true,
      measured_peak_gb: 11.2,
      quant_modes: ["generate", "train"],
      swap_modes: ["train"],
      supports_nf4: true,
      supports_int8: true,
      supports_gc: true,
    },
    heavy_model: {
      min_vram_gb: 24,
      cpu_only: false,
      low_vram_capable: false,
      measured_peak_gb: 23.8,
      quant_modes: [],
      swap_modes: [],
      supports_nf4: false,
      supports_int8: false,
      supports_gc: false,
    },
    fluidsynth: {
      min_vram_gb: 0,
      cpu_only: true,
      low_vram_capable: false,
      measured_peak_gb: null,
      quant_modes: [],
      swap_modes: [],
      supports_nf4: false,
      supports_int8: false,
      supports_gc: false,
    },
  },
};

function sampleTrainingGraph(): GraphSpec {
  return {
    version: 8,
    name: "ACE-Step Train",
    nodes: [
      {
        id: "trainer",
        type: "trainer_acestep",
        position: { x: 0, y: 0 },
        params: {
          device: "cuda",
          precision: "bf16",
          quantization_mode: "none",
          gradient_checkpointing: false,
          block_swap_resident_fraction: 1.0,
          batch_size: 4,
        },
      },
    ],
    edges: [],
  };
}

describe("gpu-profiles", () => {
  it("applies 8gb low-VRAM defaults to supported training nodes", () => {
    const { graph, appliedProfile, changedCount } = applyGpuProfileToGraph(
      sampleTrainingGraph(),
      "8gb",
      MOCK_GPU_INFO,
    );
    expect(appliedProfile).toBe("8gb");
    expect(changedCount).toBeGreaterThan(0);
    expect(graph.nodes[0].params).toMatchObject({
      device: "cuda",
      precision: "bf16",
      quantization_mode: "nf4",
      gradient_checkpointing: true,
      block_swap_resident_fraction: 0.5,
      batch_size: 1,
    });
  });

  it("resolves auto profile using detected hardware recommendation", () => {
    const { graph, appliedProfile } = applyGpuProfileToGraph(
      sampleTrainingGraph(),
      "auto",
      MOCK_GPU_INFO,
    );
    expect(appliedProfile).toBe("12gb");
    expect(graph.nodes[0].params.block_swap_resident_fraction).toBe(0.75);
    expect(graph.nodes[0].params.quantization_mode).toBe("nf4");
  });

  it("downgrades nf4 to int8 when backend does not support nf4", () => {
    const info: GpuProfileResponse = {
      ...MOCK_GPU_INFO,
      backend_fit: {
        ...MOCK_GPU_INFO.backend_fit,
        acestep: { ...MOCK_GPU_INFO.backend_fit.acestep, supports_nf4: false, supports_int8: true },
      },
    };
    const { graph } = applyGpuProfileToGraph(sampleTrainingGraph(), "8gb", info);
    expect(graph.nodes[0].params.quantization_mode).toBe("int8");
  });

  it("filters models by Fits my GPU in template-browser-logic and TemplateBrowser", () => {
    expect(backendFitsGpuProfile("acestep", "8gb", MOCK_GPU_INFO.backend_fit)).toBe(true);
    expect(backendFitsGpuProfile("fluidsynth", "8gb", MOCK_GPU_INFO.backend_fit)).toBe(true);
    expect(backendFitsGpuProfile("heavy_model", "8gb", MOCK_GPU_INFO.backend_fit)).toBe(false);
    expect(backendFitsGpuProfile("fluidsynth", "cpu", MOCK_GPU_INFO.backend_fit)).toBe(true);
    expect(backendFitsGpuProfile("acestep", "cpu", MOCK_GPU_INFO.backend_fit)).toBe(false);

    const catalog: GraphCatalog = {
      version: 8,
      node_types: [],
      saved_workflows: [],
      templates: [
        { id: "t1", name: "ACE-Step Gen", backend: "acestep", variant: null, mode: "inference" },
        { id: "t2", name: "Heavy Model Gen", backend: "heavy_model", variant: null, mode: "inference" },
        { id: "t3", name: "FluidSynth MIDI", backend: "fluidsynth", variant: null, mode: "inference" },
      ],
      backend_summary: {
        acestep: { display_name: "ACE-Step", task: { group: "Music", label: "Music" }, training: [], license_status: "standard" } as unknown as BackendSummary,
        heavy_model: { display_name: "Heavy Model", task: { group: "Music", label: "Music" }, training: [], license_status: "standard" } as unknown as BackendSummary,
        fluidsynth: { display_name: "FluidSynth", task: { group: "MIDI", label: "MIDI" }, training: [], license_status: "standard" } as unknown as BackendSummary,
      },
    };

    const filtered = filterTemplateGroups(
      catalog,
      { query: "", task: "all", license: "all", mode: "inference", excludeNonCommercial: false, excludeGated: false, fitsGpu: true },
      { effectiveProfile: "8gb", backendFit: MOCK_GPU_INFO.backend_fit },
    );
    expect(filtered.map((group) => group.backend)).toEqual(["acestep", "fluidsynth"]);

    const onOpen = vi.fn();
    render(
      <TemplateBrowser
        catalog={catalog}
        surface="chooser"
        gpuProfile="8gb"
        gpuProfileInfo={MOCK_GPU_INFO}
        onOpen={onOpen}
      />,
    );
    expect(screen.getByText("Heavy Model")).toBeTruthy();
    const fitsChip = screen.getByLabelText("Fits my GPU (8 GB)");
    fireEvent.click(fitsChip);
    expect(screen.queryByText("Heavy Model")).toBeNull();
    expect(screen.getByText("ACE-Step")).toBeTruthy();
    expect(screen.getByText("FluidSynth")).toBeTruthy();
  });

  it("fails closed when hardware capability metadata is unavailable", () => {
    const genGraph: GraphSpec = {
      version: 8,
      name: "ACE-Step Gen",
      nodes: [
        {
          id: "opt",
          type: "model_optimization",
          position: { x: 0, y: 0 },
          params: { quantization_mode: "none", block_swap_resident_fraction: 1.0, gradient_checkpointing: false },
        },
        {
          id: "rt",
          type: "runtime_acestep",
          position: { x: 0, y: 0 },
          params: { device: "cpu", precision: "fp32", batch_size: 2 },
        },
        {
          id: "infer",
          type: "inference_acestep",
          position: { x: 0, y: 0 },
          params: {},
        },
      ],
      edges: [
        { source: "opt", source_port: "optimization", target: "infer", target_port: "optimization" },
        { source: "rt", source_port: "runtime", target: "infer", target_port: "runtime" },
      ],
    };
    const { graph } = applyGpuProfileToGraph(genGraph, "8gb", null);
    expect(graph.nodes[0].params.quantization_mode).toBe("none");
    expect(graph.nodes[0].params.block_swap_resident_fraction).toBe(1.0);
    expect(graph.nodes[0].params.gradient_checkpointing).toBe(false);
    expect(graph.nodes[1].params.device).toBe("cpu");
    expect(graph.nodes[1].params.precision).toBe("fp32");

    // Missing metadata must also leave CUDA device and precision untouched under CPU and 8 GB profiles.
    const cudaBf16Graph: GraphSpec = {
      ...genGraph,
      nodes: [
        genGraph.nodes[0],
        { ...genGraph.nodes[1], params: { device: "cuda", precision: "bf16", batch_size: 2 } },
        genGraph.nodes[2],
      ],
    };
    const { graph: cpuApplied } = applyGpuProfileToGraph(cudaBf16Graph, "cpu", null);
    expect(cpuApplied.nodes[1].params.device).toBe("cuda");
    expect(cpuApplied.nodes[1].params.precision).toBe("bf16");

    const cudaFp32Graph: GraphSpec = {
      ...genGraph,
      nodes: [
        genGraph.nodes[0],
        { ...genGraph.nodes[1], params: { device: "cuda", precision: "fp32", batch_size: 2 } },
        genGraph.nodes[2],
      ],
    };
    const { graph: eightGbApplied } = applyGpuProfileToGraph(cudaFp32Graph, "8gb", null);
    expect(eightGbApplied.nodes[1].params.device).toBe("cuda");
    expect(eightGbApplied.nodes[1].params.precision).toBe("fp32");
  });

  it("preserves CPU-engine quickstart stages under all GPU profiles", () => {
    const demucsCpuGraph: GraphSpec = {
      version: 8,
      name: "Demucs Quickstart",
      nodes: [
        {
          id: "opt",
          type: "model_optimization",
          position: { x: 0, y: 0 },
          params: { quantization_mode: "none", block_swap_resident_fraction: 1.0 },
        },
        {
          id: "rt",
          type: "runtime_demucs",
          position: { x: 0, y: 0 },
          params: { device: "cpu", precision: "fp32" },
        },
        {
          id: "cond",
          type: "demucs_condition",
          position: { x: 0, y: 0 },
          params: { engine: "cpu" },
        },
        {
          id: "infer",
          type: "inference_demucs",
          position: { x: 0, y: 0 },
          params: {},
        },
      ],
      edges: [
        { source: "opt", source_port: "optimization", target: "infer", target_port: "optimization" },
        { source: "rt", source_port: "runtime", target: "infer", target_port: "runtime" },
        { source: "cond", source_port: "condition", target: "infer", target_port: "condition" },
      ],
    };
    const info: GpuProfileResponse = {
      ...MOCK_GPU_INFO,
      backend_fit: {
        ...MOCK_GPU_INFO.backend_fit,
        demucs: {
          min_vram_gb: 12,
          cpu_only: false,
          low_vram_capable: true,
          measured_peak_gb: null,
          quant_modes: ["generate"],
          swap_modes: [],
          supports_nf4: true,
          supports_int8: true,
          supports_gc: false,
        },
      },
    };
    for (const profile of ["cpu", "8gb", "12gb", "16gb", "24gb"] as const) {
      const { graph } = applyGpuProfileToGraph(demucsCpuGraph, profile, info);
      expect(graph.nodes[0].params.quantization_mode).toBe("none");
      expect(graph.nodes[1].params.device).toBe("cpu");
      expect(graph.nodes[1].params.precision).toBe("fp32");
    }
  });

  it("filters by Verified on GPU and displays verification badges in TemplateBrowser", () => {
    const catalog: GraphCatalog = {
      version: 8,
      node_types: [],
      saved_workflows: [],
      backend_summary: {
        acestep: {
          display_name: "ACE-Step",
          task: { group: "Music generation", label: "Song generation" },
          license_status: "standard",
          license_note: "Apache-2.0",
          non_commercial: false,
          gated: false,
          training: [],
          vram_label: "11.2 GB",
        } as unknown as BackendSummary,
        heavy_model: {
          display_name: "Heavy Model",
          task: { group: "Music generation", label: "Large generation" },
          license_status: "standard",
          license_note: "Apache-2.0",
          non_commercial: false,
          gated: false,
          training: [],
          vram_label: "Estimated",
        } as unknown as BackendSummary,
      },
      templates: [
        { id: "acestep:inf", name: "ACE-Step Inference", backend: "acestep", mode: "inference", variant: null },
        { id: "heavy_model:inf", name: "Heavy Model Inference", backend: "heavy_model", mode: "inference", variant: null },
      ],
    };
    const gpuInfo: GpuProfileResponse = {
      ...MOCK_GPU_INFO,
      backend_fit: {
        ...MOCK_GPU_INFO.backend_fit,
        acestep: { ...MOCK_GPU_INFO.backend_fit.acestep, verified_on_gpu: true },
        heavy_model: { ...MOCK_GPU_INFO.backend_fit.heavy_model, verified_on_gpu: false },
      },
    };
    render(
      <TemplateBrowser
        catalog={catalog}
        surface="chooser"
        gpuProfile="24gb"
        gpuProfileInfo={gpuInfo}
        onOpen={vi.fn()}
      />,
    );
    expect(screen.getByText("Unverified / Estimated")).toBeTruthy();
    const verifiedCheckbox = screen.getByLabelText("Verified on GPU");
    fireEvent.click(verifiedCheckbox);
    expect(screen.getByRole("group", { name: "ACE-Step templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "Heavy Model templates" })).toBeNull();
  });

  it("renders DSP stand-in badge in RunPassport when passport marks dsp_standin", () => {
    const run: RunRecord = {
      run_id: "run-standin",
      project_name: "demo",
      output_dir: "output/run-standin",
      status: "completed",
      stage: "done",
      current_step: 1,
      total_steps: 1,
      latest_metrics: {},
      passport: {
        workflow: "Quickstart",
        variant: "htdemucs",
        dataset: {},
        sink: "stems",
        output: "output/run-standin",
        dsp_standin: true,
      },
    };
    render(<RunPassport run={run} />);
    expect(screen.getByText("DSP stand-in (not neural model)")).toBeTruthy();
  });
});

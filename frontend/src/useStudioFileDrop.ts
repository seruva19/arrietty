import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import {
  appendMidiPathValue,
  findMidiDropTargets,
  inspectDroppedFile,
  type MidiDropTarget,
} from "./audio-workflow-metadata";
import type { PlainMediaDrop, WorkflowImportNotice } from "./StudioDropOverlay";
import type { ArrangeImportBundle } from "./daw/ArrangeWorkspace";
import type { FieldSpec, GraphCatalog, GraphSpec, StatusLevel } from "./studio-types";
import { fetchJson } from "./studio-utils";

function isExternalFileDrag(event: DragEvent): boolean {
  const types = event.dataTransfer?.types;
  if (!types) return false;
  const list = Array.from(types);
  if (list.includes("application/x-arrietty-node-type")) return false;
  return list.includes("Files");
}

function stripExtension(name: string): string {
  const base = name.split(/[\\/]/).pop() ?? name;
  return base.replace(/\.[^.]+$/, "") || base;
}

type UseStudioFileDropArgs = {
  graph: GraphSpec;
  catalog: GraphCatalog;
  onImportWorkflow?: (graph: GraphSpec) => void;
  onAddAudioInputNode?: (uploadedPath: string, fileName: string) => void;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onOpenInArrange: (bundle: ArrangeImportBundle) => void;
  onDropStatus?: (message: string, level: StatusLevel) => void;
};

export function useStudioFileDrop({
  graph,
  catalog,
  onImportWorkflow,
  onAddAudioInputNode,
  onParamChange,
  onOpenInArrange,
  onDropStatus,
}: UseStudioFileDropArgs) {
  const dragDepthRef = useRef(0);
  const dropSeqRef = useRef(0);
  const uploadingRef = useRef(false);
  const [dragActive, setDragActive] = useState(false);
  const [plainMedia, setPlainMedia] = useState<PlainMediaDrop | null>(null);
  const [importNotice, setImportNotice] = useState<WorkflowImportNotice | null>(null);
  const [uploading, setUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  useEffect(() => {
    if (!importNotice) return;
    if (importNotice.redactedPathFields.length > 0 || importNotice.unknownNodeTypes.length > 0) return;
    const timer = window.setTimeout(() => {
      setImportNotice((current) => (current?.id === importNotice.id ? null : current));
    }, 7000);
    return () => window.clearTimeout(timer);
  }, [importNotice]);

  const dismissImportNotice = useCallback(() => setImportNotice(null), []);

  useEffect(() => {
    const clearDrag = () => {
      dragDepthRef.current = 0;
      setDragActive(false);
    };
    window.addEventListener("dragend", clearDrag);
    window.addEventListener("blur", clearDrag);
    return () => {
      window.removeEventListener("dragend", clearDrag);
      window.removeEventListener("blur", clearDrag);
    };
  }, []);

  const midiTargets = useMemo(() => findMidiDropTargets(graph, catalog), [graph, catalog]);

  const onDragEnterCapture = useCallback((event: DragEvent) => {
    if (!isExternalFileDrag(event)) return;
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current += 1;
    setDragActive(true);
  }, []);

  const onDragOverCapture = useCallback((event: DragEvent) => {
    if (!isExternalFileDrag(event)) return;
    event.preventDefault();
    event.stopPropagation();
    if (event.dataTransfer) event.dataTransfer.dropEffect = "copy";
    setDragActive(true);
  }, []);

  const onDragLeaveCapture = useCallback((event: DragEvent) => {
    if (!isExternalFileDrag(event)) return;
    event.preventDefault();
    event.stopPropagation();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDragActive(false);
  }, []);

  const onDropCapture = useCallback(
    (event: DragEvent) => {
      if (!isExternalFileDrag(event)) return;
      event.preventDefault();
      event.stopPropagation();
      dragDepthRef.current = 0;
      setDragActive(false);

      if (uploadingRef.current) {
        onDropStatus?.("Wait for the current upload to finish before dropping another file.", "warning");
        return;
      }
      const files = event.dataTransfer?.files;
      if (!files || files.length === 0) return;
      if (files.length > 1) {
        onDropStatus?.("Drop one audio, MIDI, or .workflow.json file at a time.", "warning");
        return;
      }
      const dropped = files[0];
      const seq = ++dropSeqRef.current;
      void (async () => {
        const result = await inspectDroppedFile(dropped, catalog);
        if (seq !== dropSeqRef.current || uploadingRef.current) return;
        if (result.kind === "workflow") {
          onImportWorkflow?.(result.graph);
          setImportNotice({
            id: seq,
            fileName: dropped.name,
            workflowName: result.graph.name,
            backend: result.backend,
            effectiveSeed: result.effectiveSeed,
            embedMode: result.embedMode,
            redactedPathFields: result.redactedPathFields,
            unknownNodeTypes: result.unknownNodeTypes,
          });
          const meta: string[] = [];
          if (result.backend) meta.push(`backend=${result.backend}`);
          if (result.effectiveSeed !== null) meta.push(`seed=${result.effectiveSeed}`);
          if (result.embedMode) meta.push(`mode=${result.embedMode}`);
          const warnings: string[] = [];
          if (result.redactedPathFields.length > 0) {
            warnings.push(`portable paths redacted in ${result.redactedPathFields.join(", ")}`);
          }
          if (result.unknownNodeTypes.length > 0) {
            warnings.push(`unknown node type(s): ${result.unknownNodeTypes.join(", ")}`);
          }
          const detail = meta.length ? ` (${meta.join(" · ")})` : "";
          const suffix = warnings.length ? ` — ${warnings.join("; ")}` : "";
          onDropStatus?.(
            `Imported workflow "${result.graph.name}"${detail}${suffix}`,
            warnings.length ? "warning" : "success",
          );
        } else if (result.kind === "plain_media") {
          setUploadError(null);
          setPlainMedia(result);
        } else if (result.kind === "unsupported") {
          onDropStatus?.(result.reason, "warning");
        } else {
          onDropStatus?.(result.message, "error");
        }
      })();
    },
    [catalog, onDropStatus, onImportWorkflow],
  );

  const uploadMedia = useCallback(async (file: File): Promise<string | null> => {
    uploadingRef.current = true;
    setUploading(true);
    setUploadError(null);
    try {
      const response = await fetchJson<{ path: string }>(
        `/api/files/upload?name=${encodeURIComponent(file.name)}`,
        {
          method: "POST",
          headers: { "Content-Type": "application/octet-stream" },
          body: file,
        },
      );
      if (!response?.path) throw new Error("Upload succeeded without returning a workspace path.");
      return response.path;
    } catch (err) {
      setUploadError(err instanceof Error ? err.message : String(err));
      return null;
    } finally {
      uploadingRef.current = false;
      setUploading(false);
    }
  }, []);

  const handleCancel = useCallback(() => {
    if (uploadingRef.current) return;
    dropSeqRef.current += 1;
    setUploadError(null);
    setPlainMedia(null);
  }, []);

  const handleAddAudioInput = useCallback(() => {
    const target = plainMedia;
    if (!target || uploadingRef.current) return;
    dropSeqRef.current += 1;
    void (async () => {
      const uploadedPath = await uploadMedia(target.file);
      if (!uploadedPath) return;
      onAddAudioInputNode?.(uploadedPath, target.fileName);
      setPlainMedia((cur) => (cur === target ? null : cur));
    })();
  }, [onAddAudioInputNode, plainMedia, uploadMedia]);

  const handleOpenInArrange = useCallback(() => {
    const target = plainMedia;
    if (!target || !target.arrangeSupported || uploadingRef.current) return;
    dropSeqRef.current += 1;
    void (async () => {
      const uploadedPath = await uploadMedia(target.file);
      if (!uploadedPath) return;
      onOpenInArrange({
        title: stripExtension(target.fileName),
        items: [{ name: target.fileName, sourcePath: uploadedPath, kind: target.mediaKind }],
      });
      setPlainMedia((cur) => (cur === target ? null : cur));
    })();
  }, [onOpenInArrange, plainMedia, uploadMedia]);

  const handleAttachMidi = useCallback(
    (targetMidi: MidiDropTarget) => {
      const target = plainMedia;
      if (!target || uploadingRef.current) return;
      dropSeqRef.current += 1;
      void (async () => {
        const uploadedPath = await uploadMedia(target.file);
        if (!uploadedPath) return;
        const nextVal = appendMidiPathValue(
          targetMidi.node.params[targetMidi.field.key],
          uploadedPath,
          targetMidi.isMultiline,
        );
        onParamChange(targetMidi.node.id, targetMidi.field, nextVal);
        onDropStatus?.(`Attached ${target.fileName} to ${targetMidi.nodeTitle}.`, "success");
        setPlainMedia((cur) => (cur === target ? null : cur));
      })();
    },
    [onDropStatus, onParamChange, plainMedia, uploadMedia],
  );

  const handleUploadWorkspace = useCallback(() => {
    const target = plainMedia;
    if (!target || uploadingRef.current) return;
    dropSeqRef.current += 1;
    void (async () => {
      const uploadedPath = await uploadMedia(target.file);
      if (!uploadedPath) return;
      onDropStatus?.(`Uploaded ${target.fileName} to ${uploadedPath}.`, "success");
      setPlainMedia((cur) => (cur === target ? null : cur));
    })();
  }, [onDropStatus, plainMedia, uploadMedia]);

  return {
    dragActive,
    plainMedia,
    importNotice,
    midiTargets,
    uploading,
    uploadError,
    captureHandlers: {
      onDragEnterCapture,
      onDragOverCapture,
      onDragLeaveCapture,
      onDropCapture,
    },
    handleCancel,
    dismissImportNotice,
    handleAddAudioInput,
    handleOpenInArrange,
    handleAttachMidi,
    handleUploadWorkspace,
  };
}

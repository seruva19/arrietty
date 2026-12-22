import { CloseIcon } from "./studio-icons";
import { BaseEdge, EdgeLabelRenderer, getBezierPath, getSmoothStepPath, getStraightPath, type EdgeProps } from "@xyflow/react";
import { useEffect, useRef, useState, type CSSProperties } from "react";
import type { EdgePathStyle } from "./WorkflowCanvasToolbar";

export type ArriettyEdgeData = {
  onDelete?: () => void;
  pathStyle?: EdgePathStyle;
  portColor?: string;
  portKind?: string;
  stemLabel?: string;
  isSelected?: boolean;
  isHighlighted?: boolean;
  isMuted?: boolean;
  isActiveBranch?: boolean;
  simplified?: boolean;
};

export function ArriettyEdge({
  sourceX,
  sourceY,
  sourcePosition,
  targetX,
  targetY,
  targetPosition,
  style,
  markerEnd,
  selected,
  data,
}: EdgeProps) {
  const edgeData = (data || {}) as ArriettyEdgeData;
  const [isHovered, setIsHovered] = useState(false);
  const hideTimerRef = useRef<number | null>(null);

  useEffect(() => () => {
    if (hideTimerRef.current !== null) window.clearTimeout(hideTimerRef.current);
  }, []);

  const openHover = () => {
    if (hideTimerRef.current !== null) {
      window.clearTimeout(hideTimerRef.current);
      hideTimerRef.current = null;
    }
    setIsHovered(true);
  };

  const scheduleCloseHover = () => {
    if (hideTimerRef.current !== null) window.clearTimeout(hideTimerRef.current);
    hideTimerRef.current = window.setTimeout(() => {
      hideTimerRef.current = null;
      setIsHovered(false);
    }, 150);
  };

  const pathArgs = { sourceX, sourceY, sourcePosition, targetX, targetY, targetPosition };
  const [edgePath, labelX, labelY] = edgeData.pathStyle === "straight"
    ? getStraightPath({ sourceX, sourceY, targetX, targetY })
    : edgeData.pathStyle === "rounded"
      ? getSmoothStepPath({ ...pathArgs, borderRadius: 16, offset: 22 })
      : getBezierPath({ ...pathArgs, curvature: 0.36 });

  const isSelected = Boolean(selected || edgeData.isSelected);
  const isHighlighted = Boolean(edgeData.isHighlighted);
  const isActiveBranch = Boolean(edgeData.isActiveBranch);
  const isMuted = Boolean(edgeData.isMuted) && !isSelected && !isHighlighted && !isActiveBranch;
  const simplified = Boolean(edgeData.simplified);
  const showDeleteAction = Boolean(edgeData.onDelete && (isSelected || isHovered));

  const edgeClassName = [
    "arrietty-edge-path",
    isSelected ? "arrietty-edge--selected" : "",
    isHighlighted ? "arrietty-edge--highlighted" : "",
    isActiveBranch ? "arrietty-edge--active" : "",
    isMuted ? "arrietty-edge--muted" : "",
  ].filter(Boolean).join(" ");

  const mineralStroke = edgeData.portColor || "var(--mineral-slate, var(--edge-stroke))";
  const resolvedStyle: CSSProperties = {
    ...style,
    stroke: isSelected
      ? "var(--brass, var(--text))"
      : isActiveBranch
        ? "var(--brand, var(--success))"
        : mineralStroke,
    strokeOpacity: isMuted ? 0.72 : isSelected || isHighlighted || isActiveBranch ? 1 : 0.92,
  };

  return (
    <>
      <BaseEdge
        path={edgePath}
        markerEnd={markerEnd}
        style={resolvedStyle}
        className={edgeClassName}
        interactionWidth={16}
      />
      {edgeData.onDelete ? (
        <path
          d={edgePath}
          fill="none"
          stroke="transparent"
          strokeWidth={18}
          className="arrietty-edge-hover-target"
          style={{ pointerEvents: "stroke" }}
          onMouseEnter={openHover}
          onMouseLeave={scheduleCloseHover}
        />
      ) : null}
      {isActiveBranch && !simplified ? (
        <path
          d={edgePath}
          fill="none"
          className="arrietty-edge-pulse"
        />
      ) : null}
      {edgeData.stemLabel && !simplified && !showDeleteAction ? (
        <EdgeLabelRenderer>
          <div
            className="edge-action-anchor nodrag"
            style={{
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
            }}
          >
            <span
              className="edge-stem-pill"
              style={{ "--stem-edge-color": mineralStroke } as CSSProperties}
            >
              {edgeData.stemLabel}
            </span>
          </div>
        </EdgeLabelRenderer>
      ) : null}
      {showDeleteAction ? (
        <EdgeLabelRenderer>
          <div
            className="edge-action-anchor nodrag nopan"
            style={{
              transform: `translate(-50%, -50%) translate(${labelX}px, ${labelY}px)`,
            }}
            onMouseEnter={openHover}
            onMouseLeave={scheduleCloseHover}
          >
            <button
              type="button"
              className="edge-action-btn"
              onFocus={openHover}
              onBlur={scheduleCloseHover}
              onClick={(event) => {
                event.stopPropagation();
                edgeData.onDelete?.();
              }}
              aria-label="Remove link"
              title="Remove link"
            >
              <CloseIcon />
            </button>
          </div>
        </EdgeLabelRenderer>
      ) : null}
    </>
  );
}

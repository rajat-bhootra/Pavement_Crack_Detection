import { useCallback, useEffect, useRef, useState } from "react";
import type React from "react";
import type { Point } from "../types";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import { IconReset, IconUndo, IconX, IconZoomIn, IconZoomOut } from "./icons";

interface Props {
  imageUrl: string;
  points: Point[];
  onChange: (points: Point[]) => void;
  onReset?: () => void;
}

interface ViewState {
  scale: number;
  offset: { x: number; y: number };
}

const LABELS = ["P1", "P2", "P3", "P4"];
const LABEL_HINTS = ["top-left", "top-right", "bottom-right", "bottom-left"];

function clamp(value: number, low: number, high: number) {
  return Math.max(low, Math.min(high, value));
}

export function ManualPointSelector({ imageUrl, points, onChange, onReset }: Props) {
  const wrapRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const imageRef = useRef<HTMLImageElement | null>(null);
  const fitScaleRef = useRef(1);
  const draggingPoint = useRef<number | null>(null);
  const panning = useRef(false);
  const lastPointer = useRef({ x: 0, y: 0 });
  const fittedOnce = useRef(false);

  const [ready, setReady] = useState(false);
  const [view, setView] = useState<ViewState>({ scale: 1, offset: { x: 0, y: 0 } });
  const [size, setSize] = useState({ width: 800, height: 540 });

  const fit = useCallback(() => {
    const wrap = wrapRef.current;
    const image = imageRef.current;
    if (!wrap || !image) return;
    const width = wrap.clientWidth;
    const height = wrap.clientHeight;
    const scale = Math.min(width / image.naturalWidth, height / image.naturalHeight) * 0.94;
    const offset = {
      x: (width - image.naturalWidth * scale) / 2,
      y: (height - image.naturalHeight * scale) / 2,
    };
    fitScaleRef.current = scale;
    setView({ scale, offset });
  }, []);

  useEffect(() => {
    const image = new Image();
    image.onload = () => {
      imageRef.current = image;
      setReady(true);
      requestAnimationFrame(fit);
    };
    image.src = imageUrl;
    return () => {
      image.onload = null;
    };
  }, [imageUrl, fit]);

  useEffect(() => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const observer = new ResizeObserver(() => {
      const width = wrap.clientWidth;
      const height = wrap.clientHeight;
      setSize({ width, height });
      if (!fittedOnce.current) {
        fittedOnce.current = true;
        requestAnimationFrame(fit);
      }
    });
    observer.observe(wrap);
    return () => observer.disconnect();
  }, [fit]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.max(1, Math.round(size.width * dpr));
    canvas.height = Math.max(1, Math.round(size.height * dpr));
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);
    ctx.fillStyle = "#0e1116";
    ctx.fillRect(0, 0, size.width, size.height);

    const image = imageRef.current;
    if (!image) return;
    ctx.drawImage(
      image,
      view.offset.x,
      view.offset.y,
      image.naturalWidth * view.scale,
      image.naturalHeight * view.scale,
    );

    if (points.length > 1) {
      ctx.beginPath();
      points.forEach((point, index) => {
        const x = point.x * view.scale + view.offset.x;
        const y = point.y * view.scale + view.offset.y;
        if (index === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      if (points.length === 4) ctx.closePath();
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.stroke();
      if (points.length === 4) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.14)";
        ctx.fill();
      }
    }

    points.forEach((point, index) => {
      const x = point.x * view.scale + view.offset.x;
      const y = point.y * view.scale + view.offset.y;
      ctx.beginPath();
      ctx.arc(x, y, 7, 0, Math.PI * 2);
      ctx.fillStyle = "#ef4444";
      ctx.fill();
      ctx.lineWidth = 2;
      ctx.strokeStyle = "#ffffff";
      ctx.stroke();

      const label = `${LABELS[index]} · ${LABEL_HINTS[index]}`;
      ctx.font = "600 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
      const width = ctx.measureText(label).width;
      const labelX = clamp(x + 12, 4, size.width - width - 14);
      const labelY = clamp(y - 12, 14, size.height - 6);
      ctx.fillStyle = "rgba(14, 17, 22, 0.82)";
      ctx.fillRect(labelX - 4, labelY - 12, width + 8, 17);
      ctx.fillStyle = "#e8edf5";
      ctx.fillText(label, labelX, labelY);
    });
  }, [points, view, size, ready]);

  const toImage = useCallback(
    (clientX: number, clientY: number): Point | null => {
      const canvas = canvasRef.current;
      const image = imageRef.current;
      if (!canvas || !image) return null;
      const rect = canvas.getBoundingClientRect();
      const x = (clientX - rect.left - view.offset.x) / view.scale;
      const y = (clientY - rect.top - view.offset.y) / view.scale;
      return {
        x: clamp(x, 0, image.naturalWidth - 1),
        y: clamp(y, 0, image.naturalHeight - 1),
      };
    },
    [view],
  );

  const zoomAt = useCallback((factor: number, cx: number, cy: number) => {
    setView((current) => {
      const min = fitScaleRef.current * 0.5;
      const max = fitScaleRef.current * 14;
      const scale = clamp(current.scale * factor, min, max);
      const ratio = scale / current.scale;
      return {
        scale,
        offset: {
          x: cx - (cx - current.offset.x) * ratio,
          y: cy - (cy - current.offset.y) * ratio,
        },
      };
    });
  }, []);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = canvas.getBoundingClientRect();
      zoomAt(
        event.deltaY < 0 ? 1.12 : 1 / 1.12,
        event.clientX - rect.left,
        event.clientY - rect.top,
      );
    };
    canvas.addEventListener("wheel", onWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", onWheel);
  }, [zoomAt]);

  const handlePointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const screenX = event.clientX - rect.left;
    const screenY = event.clientY - rect.top;

    const hit = points.findIndex((point) => {
      const x = point.x * view.scale + view.offset.x;
      const y = point.y * view.scale + view.offset.y;
      return Math.hypot(x - screenX, y - screenY) <= 14;
    });

    canvas.setPointerCapture(event.pointerId);
    if (hit >= 0) {
      draggingPoint.current = hit;
      return;
    }
    if (event.button === 1 || event.button === 2 || event.shiftKey) {
      panning.current = true;
      lastPointer.current = { x: event.clientX, y: event.clientY };
      return;
    }
    if (points.length < 4) {
      const point = toImage(event.clientX, event.clientY);
      if (point) onChange([...points, point]);
      return;
    }
    panning.current = true;
    lastPointer.current = { x: event.clientX, y: event.clientY };
  };

  const handlePointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (draggingPoint.current !== null) {
      const point = toImage(event.clientX, event.clientY);
      if (point) {
        const next = points.slice();
        next[draggingPoint.current] = point;
        onChange(next);
      }
      return;
    }
    if (panning.current) {
      const dx = event.clientX - lastPointer.current.x;
      const dy = event.clientY - lastPointer.current.y;
      lastPointer.current = { x: event.clientX, y: event.clientY };
      setView((current) => ({
        ...current,
        offset: { x: current.offset.x + dx, y: current.offset.y + dy },
      }));
    }
  };

  const endPointer = () => {
    draggingPoint.current = null;
    panning.current = false;
  };

  return (
    <div className="overflow-hidden rounded-lg border bg-card">
      <div className="flex flex-wrap items-center gap-2 border-b bg-muted/20 p-2">
        <Badge variant="secondary">{points.length} / 4 points</Badge>
        <span className="text-[11px] text-muted-foreground">
          {points.length < 4
            ? `Next: ${LABELS[points.length]} (${LABEL_HINTS[points.length]})`
            : "Quadrilateral complete"}
        </span>
        <span className="hidden flex-1 sm:block" />
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onChange(points.slice(0, -1))}
          disabled={points.length === 0}
        >
          <IconUndo /> Undo
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="sm"
          onClick={() => onChange([])}
          disabled={points.length === 0}
        >
          <IconX /> Clear
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="icon-sm"
          title="Zoom in"
          onClick={() => zoomAt(1.25, size.width / 2, size.height / 2)}
        >
          <IconZoomIn />
        </Button>
        <Button
          type="button"
          variant="secondary"
          size="icon-sm"
          title="Zoom out"
          onClick={() => zoomAt(1 / 1.25, size.width / 2, size.height / 2)}
        >
          <IconZoomOut />
        </Button>
        <Button type="button" variant="secondary" size="sm" onClick={fit}>
          <IconReset /> Fit
        </Button>
        {onReset && (
          <Button type="button" variant="ghost" size="sm" onClick={onReset}>
            Reset all
          </Button>
        )}
      </div>
      <div
        className="relative h-[360px] w-full overflow-hidden bg-[#0e1116] sm:h-[460px] lg:h-[560px]"
        ref={wrapRef}
      >
        <canvas
          ref={canvasRef}
          className="block h-full w-full touch-none"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endPointer}
          onPointerCancel={endPointer}
          onContextMenu={(event) => event.preventDefault()}
        />
        <div className="pointer-events-none absolute bottom-2 left-1/2 w-[calc(100%-1rem)] -translate-x-1/2 rounded-md border border-white/10 bg-black/60 px-3 py-2 text-center text-[11px] leading-relaxed text-white/80">
          Click to place P1 (top-left), P2 (top-right), P3 (bottom-right), P4
          (bottom-left). Drag a point to reposition it. Shift-drag or right-drag to
          pan, scroll to zoom.
        </div>
      </div>
    </div>
  );
}

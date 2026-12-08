import { useEffect, useRef, useState } from "react";
import { cn } from "../lib/utils";
import { Button } from "./ui/button";
import { IconDownload, IconReset, IconX, IconZoomIn, IconZoomOut } from "./icons";

interface Props {
  src: string;
  title: string;
  onClose: () => void;
}

export function ImageViewer({ src, title, onClose }: Props) {
  const stageRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [scale, setScale] = useState(1);
  const [offset, setOffset] = useState({ x: 0, y: 0 });
  const [dragging, setDragging] = useState(false);
  const dragStart = useRef({ x: 0, y: 0, ox: 0, oy: 0 });

  useEffect(() => {
    const handler = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [onClose]);

  const fit = () => {
    const stage = stageRef.current;
    const image = imgRef.current;
    if (!stage || !image) return;
    const fitScale = Math.min(
      (stage.clientWidth * 0.94) / image.naturalWidth,
      (stage.clientHeight * 0.94) / image.naturalHeight,
    );
    setScale(Math.max(0.05, fitScale));
    setOffset({ x: 0, y: 0 });
  };

  const onWheel = (event: React.WheelEvent) => {
    event.preventDefault();
    const factor = event.deltaY < 0 ? 1.12 : 1 / 1.12;
    setScale((current) => Math.min(20, Math.max(0.05, current * factor)));
  };

  const onPointerDown = (event: React.PointerEvent) => {
    (event.target as HTMLElement).setPointerCapture?.(event.pointerId);
    setDragging(true);
    dragStart.current = {
      x: event.clientX,
      y: event.clientY,
      ox: offset.x,
      oy: offset.y,
    };
  };

  const onPointerMove = (event: React.PointerEvent) => {
    if (!dragging) return;
    setOffset({
      x: dragStart.current.ox + (event.clientX - dragStart.current.x),
      y: dragStart.current.oy + (event.clientY - dragStart.current.y),
    });
  };

  return (
    <div
      className="fixed inset-0 z-[60] flex flex-col bg-black/95 text-white backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex flex-col gap-2 border-b border-white/10 bg-black/60 px-3 py-2 sm:flex-row sm:items-center sm:justify-between sm:px-4"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="truncate text-sm font-medium">{title}</div>
        <div className="flex flex-wrap items-center gap-1">
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            title="Zoom out"
            className="text-white hover:bg-white/15 hover:text-white"
            onClick={() => setScale((value) => Math.max(0.05, value / 1.25))}
          >
            <IconZoomOut />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            title="Zoom in"
            className="text-white hover:bg-white/15 hover:text-white"
            onClick={() => setScale((value) => Math.min(20, value * 1.25))}
          >
            <IconZoomIn />
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="text-white hover:bg-white/15 hover:text-white"
            onClick={fit}
          >
            <IconReset /> Fit
          </Button>
          <Button
            asChild
            variant="ghost"
            size="sm"
            className="text-white hover:bg-white/15 hover:text-white"
          >
            <a href={src} download target="_blank" rel="noreferrer">
              <IconDownload /> Download
            </a>
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="icon-sm"
            title="Close"
            className="text-white hover:bg-white/15 hover:text-white"
            onClick={onClose}
          >
            <IconX />
          </Button>
        </div>
      </div>
      <div
        ref={stageRef}
        className={cn(
          "flex min-h-0 flex-1 items-center justify-center overflow-hidden",
          dragging ? "cursor-grabbing" : "cursor-grab",
        )}
        onClick={(event) => event.stopPropagation()}
        onWheel={onWheel}
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={() => setDragging(false)}
        onPointerCancel={() => setDragging(false)}
        onDoubleClick={fit}
      >
        <img
          ref={imgRef}
          src={src}
          alt={title}
          draggable={false}
          onLoad={fit}
          className="max-h-none max-w-none select-none"
          style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
        />
      </div>
    </div>
  );
}

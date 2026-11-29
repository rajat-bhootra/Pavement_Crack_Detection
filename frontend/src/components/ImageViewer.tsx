import { useEffect, useRef, useState } from "react";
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
    <div className="viewer-backdrop" onClick={onClose}>
      <div className="viewer-head" onClick={(event) => event.stopPropagation()}>
        <div className="viewer-title">{title}</div>
        <div className="viewer-tools">
          <button
            type="button"
            className="btn btn-sm btn-icon"
            title="Zoom out"
            onClick={() => setScale((value) => Math.max(0.05, value / 1.25))}
          >
            <IconZoomOut />
          </button>
          <button
            type="button"
            className="btn btn-sm btn-icon"
            title="Zoom in"
            onClick={() => setScale((value) => Math.min(20, value * 1.25))}
          >
            <IconZoomIn />
          </button>
          <button type="button" className="btn btn-sm" onClick={fit}>
            <IconReset /> Fit
          </button>
          <a className="btn btn-sm" href={src} download target="_blank" rel="noreferrer">
            <IconDownload /> Download
          </a>
          <button type="button" className="btn btn-sm btn-icon" onClick={onClose}>
            <IconX />
          </button>
        </div>
      </div>
      <div
        ref={stageRef}
        className={`viewer-stage ${dragging ? "dragging" : ""}`}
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
          style={{ transform: `translate(${offset.x}px, ${offset.y}px) scale(${scale})` }}
        />
      </div>
    </div>
  );
}

import { useState } from "react";
import { fileUrl } from "../services/api";
import { IconDownload, IconZoomIn } from "./icons";
import { ImageViewer } from "./ImageViewer";

interface Props {
  title: string;
  src: string | null | undefined;
  emptyText?: string;
  compact?: boolean;
  subtitle?: string;
}

export function ImageCard({ title, src, emptyText, compact, subtitle }: Props) {
  const [open, setOpen] = useState(false);
  const resolved = src ? fileUrl(src) : null;

  return (
    <div className="image-card">
      <div className="image-card-head">
        <div>
          <div>{title}</div>
          {subtitle && <div className="tiny muted" style={{ fontWeight: 400 }}>{subtitle}</div>}
        </div>
        {resolved && (
          <div className="row" style={{ gap: 4 }}>
            <button
              type="button"
              className="btn btn-ghost btn-sm btn-icon"
              title="Open viewer"
              onClick={() => setOpen(true)}
            >
              <IconZoomIn />
            </button>
            <a
              className="btn btn-ghost btn-sm btn-icon"
              title="Download"
              href={resolved}
              download
              target="_blank"
              rel="noreferrer"
            >
              <IconDownload />
            </a>
          </div>
        )}
      </div>
      <div
        className={`image-frame ${compact ? "compact" : ""}`}
        onClick={() => resolved && setOpen(true)}
      >
        {resolved ? (
          <img src={resolved} alt={title} loading="lazy" />
        ) : (
          <div className="image-empty">{emptyText ?? "Not available yet"}</div>
        )}
      </div>
      {open && resolved && (
        <ImageViewer src={resolved} title={title} onClose={() => setOpen(false)} />
      )}
    </div>
  );
}

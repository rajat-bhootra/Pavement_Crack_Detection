import { useState } from "react";
import { cn } from "../lib/utils";
import { fileUrl } from "../services/api";
import { Button } from "./ui/button";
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
    <div className="overflow-hidden rounded-lg border bg-card">
      <div className="flex items-start justify-between gap-3 border-b bg-muted/20 px-3 py-2">
        <div className="min-w-0">
          <div className="text-xs font-medium">{title}</div>
          {subtitle && (
            <div className="mt-0.5 text-[11px] font-normal leading-relaxed text-muted-foreground">
              {subtitle}
            </div>
          )}
        </div>
        {resolved && (
          <div className="flex shrink-0 items-center gap-0.5">
            <Button
              type="button"
              variant="ghost"
              size="icon-sm"
              title="Open viewer"
              onClick={() => setOpen(true)}
            >
              <IconZoomIn />
            </Button>
            <Button asChild variant="ghost" size="icon-sm">
              <a
                title="Download"
                href={resolved}
                download
                target="_blank"
                rel="noreferrer"
              >
                <IconDownload />
              </a>
            </Button>
          </div>
        )}
      </div>
      {resolved ? (
        <button
          type="button"
          className="flex min-h-[180px] w-full items-center justify-center bg-muted/10 p-2 transition-colors hover:bg-muted/20"
          onClick={() => setOpen(true)}
        >
          <img
            src={resolved}
            alt={title}
            loading="lazy"
            className={cn(
              "mx-auto block h-auto w-auto max-w-full rounded object-contain",
              compact ? "max-h-[300px]" : "max-h-[520px]",
            )}
          />
        </button>
      ) : (
        <div
          className={cn(
            "flex items-center justify-center bg-muted/10 px-4 text-center text-xs text-muted-foreground",
            compact ? "min-h-[140px]" : "min-h-[180px]",
          )}
        >
          {emptyText ?? "Not available yet"}
        </div>
      )}
      {open && resolved && (
        <ImageViewer src={resolved} title={title} onClose={() => setOpen(false)} />
      )}
    </div>
  );
}

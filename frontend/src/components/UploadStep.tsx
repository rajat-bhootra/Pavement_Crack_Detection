import { useRef, useState } from "react";
import type React from "react";
import type { Analysis } from "../types";
import { api, ApiError } from "../services/api";
import { Alert, AlertDescription } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "./ui/card";
import { Spinner } from "./ui/spinner";
import { IconImage, IconUpload, IconX } from "./icons";

interface Props {
  onUploaded: (analysis: Analysis) => void;
  onError: (error: unknown) => void;
}

const ACCEPTED = ["image/jpeg", "image/png", "image/webp", "image/bmp"];
const EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp", ".bmp"];
const MAX_BYTES = 25 * 1024 * 1024;

interface Selection {
  file: File;
  url: string;
  width: number;
  height: number;
}

export function UploadStep({ onUploaded, onError }: Props) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [dragging, setDragging] = useState(false);
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const pick = () => inputRef.current?.click();

  const handleFile = async (file: File) => {
    setLocalError(null);
    const extension = `.${file.name.split(".").pop()?.toLowerCase() ?? ""}`;
    if (!ACCEPTED.includes(file.type) && !EXTENSIONS.includes(extension)) {
      setLocalError("Unsupported file type. Use JPG, JPEG, PNG, WEBP or BMP.");
      return;
    }
    if (file.size > MAX_BYTES) {
      setLocalError("File is larger than the 25 MB limit.");
      return;
    }
    const url = URL.createObjectURL(file);
    try {
      const image = await new Promise<HTMLImageElement>((resolve, reject) => {
        const element = new Image();
        element.onload = () => resolve(element);
        element.onerror = () => reject(new Error("Could not read image"));
        element.src = url;
      });
      if (selection) URL.revokeObjectURL(selection.url);
      setSelection({
        file,
        url,
        width: image.naturalWidth,
        height: image.naturalHeight,
      });
    } catch {
      URL.revokeObjectURL(url);
      setLocalError("The selected file is not a readable image.");
    }
  };

  const onDrop = (event: React.DragEvent) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) void handleFile(file);
  };

  const upload = async () => {
    if (!selection) return;
    setBusy(true);
    setLocalError(null);
    try {
      const analysis = await api.upload(selection.file);
      onUploaded(analysis);
    } catch (error) {
      if (error instanceof ApiError) setLocalError(error.message);
      onError(error);
    } finally {
      setBusy(false);
    }
  };

  const clear = () => {
    if (selection) URL.revokeObjectURL(selection.url);
    setSelection(null);
    setLocalError(null);
    if (inputRef.current) inputRef.current.value = "";
  };

  return (
    <Card>
      <CardHeader>
        <div className="space-y-1">
          <CardTitle>Upload a road image</CardTitle>
          <CardDescription>
            The original file is stored unchanged. JPG, JPEG, PNG, WEBP or BMP, up to
            25 MB.
          </CardDescription>
        </div>
        {selection && (
          <Button type="button" variant="secondary" size="sm" onClick={clear}>
            <IconX /> Replace image
          </Button>
        )}
      </CardHeader>
      <CardContent className="space-y-4">
        <input
          ref={inputRef}
          className="hidden"
          type="file"
          accept={ACCEPTED.join(",")}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void handleFile(file);
          }}
        />

        {!selection && (
          <div
            className={`flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-12 text-center transition-colors ${
              dragging
                ? "border-primary bg-primary/5"
                : "border-border bg-muted/20 hover:border-primary/50 hover:bg-primary/5"
            }`}
            onClick={pick}
            onDragOver={(event) => {
              event.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            role="button"
            tabIndex={0}
            onKeyDown={(event) => {
              if (event.key === "Enter" || event.key === " ") {
                event.preventDefault();
                pick();
              }
            }}
          >
            <div className="mb-3 grid h-12 w-12 place-items-center rounded-full bg-primary/10 text-primary">
              <IconUpload width={22} height={22} />
            </div>
            <h3 className="text-sm font-semibold">Drag and drop an image here</h3>
            <p className="mt-1 text-xs text-muted-foreground">
              or click to browse your files
            </p>
          </div>
        )}

        {selection && (
          <div className="grid gap-5 lg:grid-cols-[minmax(0,1.4fr)_minmax(280px,1fr)]">
            <div className="overflow-hidden rounded-lg border bg-muted/20">
              <div className="flex items-center justify-between gap-2 border-b bg-card px-3 py-2">
                <span className="text-xs font-medium">Preview</span>
                <Badge variant="outline" className="max-w-[60%]">
                  <IconImage width={12} height={12} />
                  <span className="truncate">{selection.file.name}</span>
                </Badge>
              </div>
              <div className="flex min-h-[220px] items-center justify-center p-2">
                <img
                  src={selection.url}
                  alt="Selected road"
                  className="max-h-[420px] w-full rounded object-contain"
                />
              </div>
            </div>
            <div className="flex flex-col gap-4">
              <div className="space-y-3">
                <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                  Image details
                </div>
                <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-2 text-sm">
                  <dt className="text-muted-foreground">Filename</dt>
                  <dd className="truncate text-right" title={selection.file.name}>
                    {selection.file.name}
                  </dd>
                  <dt className="text-muted-foreground">Dimensions</dt>
                  <dd className="text-right">
                    {selection.width} × {selection.height} px
                  </dd>
                  <dt className="text-muted-foreground">File size</dt>
                  <dd className="text-right">
                    {(selection.file.size / (1024 * 1024)).toFixed(2)} MB
                  </dd>
                  <dt className="text-muted-foreground">Type</dt>
                  <dd className="text-right">{selection.file.type || "image"}</dd>
                </dl>
              </div>
              <div className="flex flex-wrap gap-2">
                <Button type="button" onClick={upload} disabled={busy}>
                  {busy ? <Spinner /> : <IconUpload />}
                  {busy ? "Uploading…" : "Upload and continue"}
                </Button>
                <Button type="button" variant="secondary" onClick={pick}>
                  Choose another
                </Button>
              </div>
            </div>
          </div>
        )}

        {localError && (
          <Alert variant="destructive">
            <AlertDescription>{localError}</AlertDescription>
          </Alert>
        )}
      </CardContent>
    </Card>
  );
}

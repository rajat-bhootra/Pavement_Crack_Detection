import { useRef, useState } from "react";
import type React from "react";
import type { Analysis } from "../types";
import { api, ApiError } from "../services/api";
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
    <div className="card">
      <div className="card-head">
        <div>
          <h2>Upload a road image</h2>
          <div className="sub">
            The original file is stored unchanged. JPG, JPEG, PNG, WEBP or BMP, up
            to 25 MB.
          </div>
        </div>
        {selection && (
          <button type="button" className="btn btn-secondary btn-sm" onClick={clear}>
            <IconX /> Replace image
          </button>
        )}
      </div>
      <div className="card-body stack">
        <input
          ref={inputRef}
          className="hidden-input"
          type="file"
          accept={ACCEPTED.join(",")}
          onChange={(event) => {
            const file = event.target.files?.[0];
            if (file) void handleFile(file);
          }}
        />

        {!selection && (
          <div
            className={`dropzone ${dragging ? "dragging" : ""}`}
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
              if (event.key === "Enter" || event.key === " ") pick();
            }}
          >
            <div className="dropzone-icon">
              <IconUpload width={22} height={22} />
            </div>
            <h3>Drag and drop an image here</h3>
            <p>or click to browse your files</p>
          </div>
        )}

        {selection && (
          <div className="split">
            <div className="image-card">
              <div className="image-card-head">
                <span>Preview</span>
                <span className="badge badge-neutral">
                  <IconImage width={12} height={12} /> {selection.file.name}
                </span>
              </div>
              <div className="image-frame">
                <img src={selection.url} alt="Selected road" />
              </div>
            </div>
            <div className="stack">
              <div>
                <div className="section-title">Image details</div>
                <dl className="kv">
                  <dt>Filename</dt>
                  <dd>{selection.file.name}</dd>
                  <dt>Dimensions</dt>
                  <dd>
                    {selection.width} × {selection.height} px
                  </dd>
                  <dt>File size</dt>
                  <dd>{(selection.file.size / (1024 * 1024)).toFixed(2)} MB</dd>
                  <dt>Type</dt>
                  <dd>{selection.file.type || "image"}</dd>
                </dl>
              </div>
              <div className="row">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={upload}
                  disabled={busy}
                >
                  {busy ? <span className="spinner light" /> : <IconUpload />}
                  {busy ? "Uploading…" : "Upload and continue"}
                </button>
                <button type="button" className="btn btn-secondary" onClick={pick}>
                  Choose another
                </button>
              </div>
            </div>
          </div>
        )}

        {localError && <div className="alert alert-error">{localError}</div>}
      </div>
    </div>
  );
}

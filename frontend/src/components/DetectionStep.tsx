import { useEffect, useMemo, useState } from "react";
import type { Analysis, Health, ModelSummary } from "../types";
import { api, ApiError } from "../services/api";
import {
  CLASS_OPTIONS,
  classBadge,
  className as classLabel,
  formatNumber,
} from "../lib/format";
import { ImageCard } from "./ImageCard";
import { Alert, AlertDescription, AlertTitle } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "./ui/card";
import { Checkbox } from "./ui/checkbox";
import { Label } from "./ui/label";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "./ui/select";
import { Slider } from "./ui/slider";
import { Spinner } from "./ui/spinner";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "./ui/table";
import { IconArrowRight, IconCpu, IconPlay } from "./icons";

interface Props {
  analysis: Analysis;
  health: Health | null;
  onAnalysis: (analysis: Analysis) => void;
  onNext: () => void;
  onError: (error: unknown) => void;
}

export function DetectionStep({
  analysis,
  health,
  onAnalysis,
  onNext,
  onError,
}: Props) {
  const existing = analysis.detection;
  const defaults = health?.settings;
  const [models, setModels] = useState<ModelSummary[]>([]);
  const [model, setModel] = useState(existing?.model ?? defaults?.default_model ?? "");
  const [confidence, setConfidence] = useState(existing?.confidence ?? defaults?.confidence ?? 0.25);
  const [iou, setIou] = useState(existing?.iou ?? defaults?.iou ?? 0.7);
  const [imgsz, setImgsz] = useState(existing?.imgsz ?? defaults?.imgsz ?? 960);
  const [device, setDevice] = useState(defaults?.device ?? "auto");
  const [selectedClasses, setSelectedClasses] = useState<number[]>(
    existing?.classes ?? CLASS_OPTIONS.map((option) => option.id),
  );
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  useEffect(() => {
    api
      .listModels()
      .then((response) => {
        setModels(response.models);
        setModel((current) => {
          if (current) return current;
          const fallback = response.models.find((item) => item.has_checkpoint);
          return response.default ?? fallback?.id ?? "";
        });
      })
      .catch((error) => onError(error));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const availableModels = useMemo(
    () => models.filter((item) => item.has_checkpoint),
    [models],
  );

  const allSelected = selectedClasses.length === CLASS_OPTIONS.length;

  const toggleClass = (id: number) => {
    setSelectedClasses((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id].sort(),
    );
  };

  const run = async () => {
    setLocalError(null);
    if (!model) {
      setLocalError("Select a model with an available checkpoint.");
      return;
    }
    if (selectedClasses.length === 0) {
      setLocalError("Select at least one damage class.");
      return;
    }
    setBusy(true);
    try {
      await api.detect(analysis.analysis_id, {
        model,
        confidence,
        iou,
        imgsz,
        classes: allSelected ? null : selectedClasses,
        device: device === "auto" ? undefined : device,
      });
      const fresh = await api.getAnalysis(analysis.analysis_id);
      onAnalysis(fresh);
    } catch (error) {
      if (error instanceof ApiError) setLocalError(error.message);
      onError(error);
    } finally {
      setBusy(false);
    }
  };

  const detection = analysis.detection;
  const hasDetections = (detection?.count ?? 0) > 0;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Detect damage with YOLOv8</CardTitle>
          {detection && (
            <Badge variant={hasDetections ? "success" : "warning"}>
              {detection.count} detection{detection.count === 1 ? "" : "s"}
            </Badge>
          )}
        </CardHeader>
        <CardContent className="space-y-5">
          <div className="grid gap-5 md:grid-cols-2">
            <div className="space-y-1.5">
              <Label htmlFor="model">Model</Label>
              <Select
                value={model || undefined}
                onValueChange={setModel}
                disabled={availableModels.length === 0}
              >
                <SelectTrigger id="model">
                  <SelectValue placeholder="No models found" />
                </SelectTrigger>
                <SelectContent>
                  {availableModels.map((item) => (
                    <SelectItem key={item.id} value={item.id}>
                      {item.name}
                      {item.val_map50_95 != null
                        ? ` · mAP50-95 ${item.val_map50_95.toFixed(3)}`
                        : ""}
                      {item.is_default ? " (default)" : ""}
                    </SelectItem>
                  ))}
                </SelectContent>
              </Select>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                {availableModels.length} model{availableModels.length === 1 ? "" : "s"} with a
                usable checkpoint
              </p>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="device">Device</Label>
              <Select value={device} onValueChange={setDevice}>
                <SelectTrigger id="device">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="auto">Automatic (CUDA when available)</SelectItem>
                  <SelectItem value="cuda:0" disabled={!health?.device.cuda_available}>
                    CUDA GPU
                  </SelectItem>
                  <SelectItem value="cpu">CPU</SelectItem>
                </SelectContent>
              </Select>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                {health?.device.device_description ?? "Device status unavailable"}
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label>Confidence threshold</Label>
                <span className="font-mono text-xs text-muted-foreground">
                  {confidence.toFixed(2)}
                </span>
              </div>
              <Slider
                min={0.05}
                max={0.95}
                step={0.05}
                value={[confidence]}
                onValueChange={([value]) => setConfidence(value)}
                aria-label="Confidence threshold"
              />
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                Lower values find more damage but add false positives.
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <Label>NMS IoU threshold</Label>
                <span className="font-mono text-xs text-muted-foreground">
                  {iou.toFixed(2)}
                </span>
              </div>
              <Slider
                min={0.1}
                max={0.95}
                step={0.05}
                value={[iou]}
                onValueChange={([value]) => setIou(value)}
                aria-label="NMS IoU threshold"
              />
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                Controls overlap suppression between boxes.
              </p>
            </div>

            <div className="space-y-1.5">
              <Label htmlFor="imgsz">Inference size (px)</Label>
              <Select
                value={String(imgsz)}
                onValueChange={(value) => setImgsz(Number(value))}
              >
                <SelectTrigger id="imgsz">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectItem value="640">640</SelectItem>
                  <SelectItem value="960">960</SelectItem>
                  <SelectItem value="1280">1280</SelectItem>
                </SelectContent>
              </Select>
              <p className="text-[11px] leading-relaxed text-muted-foreground">
                YOLO input size; the overlay stays at the BEV resolution. Larger
                sizes cost more VRAM.
              </p>
            </div>

            <div className="space-y-1.5">
              <Label>Damage classes</Label>
              <div className="grid grid-cols-2 gap-2">
                {CLASS_OPTIONS.map((option) => (
                  <label
                    key={option.id}
                    className="flex items-center gap-2 rounded-md border px-2.5 py-2 text-xs transition-colors hover:bg-muted/40"
                  >
                    <Checkbox
                      checked={selectedClasses.includes(option.id)}
                      onCheckedChange={() => toggleClass(option.id)}
                    />
                    <span>{option.name}</span>
                  </label>
                ))}
              </div>
            </div>
          </div>

          {localError && (
            <Alert variant="destructive">
              <AlertDescription>{localError}</AlertDescription>
            </Alert>
          )}

          <div className="flex flex-col gap-3 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
              <IconCpu width={13} height={13} />
              <span>{health?.device.selected_device ?? "auto"}</span>
              <span>·</span>
              <span>{health?.device.torch_version ?? "torch"}</span>
              <span>·</span>
              <span>CUDA {health?.device.cuda_available ? "available" : "unavailable"}</span>
            </div>
            <Button type="button" onClick={run} disabled={busy}>
              {busy ? <Spinner /> : <IconPlay />}
              {busy ? "Running inference…" : detection ? "Re-run detection" : "Run detection"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {detection && (
        <Card>
          <CardHeader>
            <div className="space-y-1">
              <CardTitle>Detection results</CardTitle>
              <CardDescription>
                {detection.model_display_name} · {detection.count} detection
                {detection.count === 1 ? "" : "s"} · {formatNumber(detection.inference_time_s, 2)} s
              </CardDescription>
            </div>
            <Badge variant="outline" className="w-fit">
              imgsz {detection.imgsz} · IoU {detection.iou.toFixed(2)} · conf{" "}
              {detection.confidence.toFixed(2)}
            </Badge>
          </CardHeader>
          <CardContent className="space-y-5">
            {!hasDetections && (
              <Alert variant="warning">
                <AlertTitle>No damage detected.</AlertTitle>
                <AlertDescription>
                  {detection.message ??
                    "Try a lower confidence threshold, a different model, or a larger inference size."}
                </AlertDescription>
              </Alert>
            )}

            <div className="grid gap-5 md:grid-cols-2">
              <ImageCard title="YOLO detections" src={detection.annotated_url} />
              <div className="space-y-4">
                <div className="space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
                    Class breakdown
                  </div>
                  {hasDetections ? (
                    <div className="space-y-1.5">
                      {Object.entries(
                        detection.detections.reduce<Record<string, number>>((acc, item) => {
                          const key = classLabel(item.class_id, item.class_name);
                          acc[key] = (acc[key] ?? 0) + 1;
                          return acc;
                        }, {}),
                      ).map(([label, count]) => (
                        <div key={label} className="flex items-center justify-between gap-3 text-sm">
                          <span>{label}</span>
                          <Badge variant="secondary">{count}</Badge>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="text-xs text-muted-foreground">No classes detected.</div>
                  )}
                </div>
                <Button
                  type="button"
                  onClick={onNext}
                  disabled={!hasDetections}
                >
                  <IconArrowRight /> Continue to segmentation
                </Button>
              </div>
            </div>

            {hasDetections && (
              <Table>
                <TableHeader>
                  <TableRow>
                    <TableHead>#</TableHead>
                    <TableHead>Class</TableHead>
                    <TableHead>Confidence</TableHead>
                    <TableHead>Box (x1, y1, x2, y2)</TableHead>
                    <TableHead>Size</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {detection.detections.map((item) => (
                    <TableRow key={item.detection_id}>
                      <TableCell>#{item.detection_id}</TableCell>
                      <TableCell>
                        <Badge variant={classBadge(item.class_id)}>
                          {classLabel(item.class_id, item.class_name)}
                        </Badge>
                      </TableCell>
                      <TableCell>{formatNumber(item.confidence, 3)}</TableCell>
                      <TableCell className="font-mono text-[11px]">
                        {item.x1.toFixed(0)}, {item.y1.toFixed(0)}, {item.x2.toFixed(0)},{" "}
                        {item.y2.toFixed(0)}
                      </TableCell>
                      <TableCell className="text-xs">
                        {item.yolo_bbox_width_px.toFixed(0)} ×{" "}
                        {item.yolo_bbox_height_px.toFixed(0)} px
                      </TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

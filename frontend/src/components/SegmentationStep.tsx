import { useState } from "react";
import type { Analysis, SegmentationItem } from "../types";
import { api, ApiError, fileUrl } from "../services/api";
import {
  classBadge,
  className as classLabel,
  formatArea,
  formatMeters,
  formatMillimetres,
  formatNumber,
  formatPx,
} from "../lib/format";
import { ImageCard } from "./ImageCard";
import { Alert, AlertDescription } from "./ui/alert";
import { Badge } from "./ui/badge";
import { Button } from "./ui/button";
import {
  Card,
  CardContent,
  CardHeader,
  CardTitle,
} from "./ui/card";
import { Checkbox } from "./ui/checkbox";
import { Spinner } from "./ui/spinner";
import { IconArrowRight, IconLayers } from "./icons";

interface Props {
  analysis: Analysis;
  onAnalysis: (analysis: Analysis) => void;
  onNext: () => void;
  onError: (error: unknown) => void;
}

function metricRows(item: SegmentationItem): { label: string; value: string }[] {
  const measurement = item.measurement;
  if (!measurement) return [];
  const calibrated = measurement.calibration_status === "calibrated";
  const meaningfulLength = measurement.emphasis?.length_meaningful ?? false;
  const rows: { label: string; value: string }[] = [];

  if (meaningfulLength) {
    rows.push({
      label: "Length",
      value: calibrated
        ? formatMeters(measurement.physical_main_path_m ?? measurement.physical_length_m)
        : formatPx(measurement.main_path_length_px ?? measurement.skeleton_length_px),
    });
    rows.push({
      label: "Width",
      value: calibrated
        ? formatMillimetres(measurement.physical_mean_width_mm)
        : formatPx(measurement.mean_width_px),
    });
  } else {
    rows.push({
      label: "Width / diameter",
      value: formatPx(measurement.equivalent_diameter_px),
    });
  }

  rows.push({
    label: "Area",
    value: calibrated
      ? formatArea(measurement.physical_area_m2)
      : `${formatNumber(measurement.mask_area_px, 0)} px²`,
  });
  return rows;
}

export function SegmentationStep({ analysis, onAnalysis, onNext, onError }: Props) {
  const detections = analysis.detection?.detections ?? [];
  const existing = analysis.segmentation;
  const [selected, setSelected] = useState<number[]>(
    existing?.items.map((item) => item.detection_id) ?? detections.map((item) => item.detection_id),
  );
  const [busy, setBusy] = useState(false);
  const [localError, setLocalError] = useState<string | null>(null);

  const toggle = (id: number) => {
    setSelected((current) =>
      current.includes(id) ? current.filter((value) => value !== id) : [...current, id],
    );
  };

  const run = async () => {
    setLocalError(null);
    if (selected.length === 0) {
      setLocalError("Select at least one detection to segment.");
      return;
    }
    setBusy(true);
    try {
      await api.segment(analysis.analysis_id, {
        detection_ids: selected.length === detections.length ? null : selected,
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

  const segmentation = analysis.segmentation;
  const successes = segmentation?.items.filter((item) => item.status === "success") ?? [];

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <CardTitle>Segment damage with MobileSAM</CardTitle>
          {segmentation && (
            <Badge variant="secondary">
              {segmentation.successes}/{segmentation.attempted} segmented
            </Badge>
          )}
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="space-y-2">
            <div className="text-[11px] font-semibold uppercase tracking-wider text-muted-foreground">
              Detections to segment
            </div>
            <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
              {detections.map((item) => (
                <label
                  key={item.detection_id}
                  className={`flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-sm transition-colors ${
                    selected.includes(item.detection_id)
                      ? "border-primary/50 bg-primary/5"
                      : "hover:bg-muted/40"
                  }`}
                >
                  <Checkbox
                    checked={selected.includes(item.detection_id)}
                    onCheckedChange={() => toggle(item.detection_id)}
                  />
                  <Badge variant={classBadge(item.class_id)}>#{item.detection_id}</Badge>
                  <span className="min-w-0 flex-1 truncate">
                    {classLabel(item.class_id, item.class_name)}
                  </span>
                  <span className="text-[11px] text-muted-foreground">
                    {formatNumber(item.confidence, 2)}
                  </span>
                </label>
              ))}
            </div>
          </div>

          {localError && (
            <Alert variant="destructive">
              <AlertDescription>{localError}</AlertDescription>
            </Alert>
          )}

          <div className="flex flex-col gap-3 border-t pt-4 sm:flex-row sm:items-center sm:justify-between">
            <div className="text-xs text-muted-foreground">
              {selected.length} of {detections.length} selected
            </div>
            <Button
              type="button"
              onClick={run}
              disabled={busy || detections.length === 0}
            >
              {busy ? <Spinner /> : <IconLayers />}
              {busy ? "Segmenting…" : segmentation ? "Re-run segmentation" : "Run segmentation"}
            </Button>
          </div>
        </CardContent>
      </Card>

      {segmentation && (
        <Card>
          <CardHeader>
            <CardTitle>Segmentation results</CardTitle>
          </CardHeader>
          <CardContent className="space-y-5">
            {segmentation.overview_url && (
              <ImageCard
                title="Combined segmentation overview"
                src={segmentation.overview_url}
                subtitle="Segmentation masks and detection boxes"
              />
            )}

            {segmentation.failures > 0 && (
              <div className="text-xs text-muted-foreground">
                {segmentation.failures} detection
                {segmentation.failures === 1 ? "" : "s"} could not be segmented.
              </div>
            )}

            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {segmentation.items.map((item) => (
                <div key={item.detection_id} className="space-y-3 rounded-lg border p-3">
                  <div className="flex items-center justify-between gap-2">
                    <Badge variant={classBadge(item.class_id)}>
                      #{item.detection_id} {classLabel(item.class_id, item.class_name)}
                    </Badge>
                    <Badge
                      variant={item.status === "success" ? "success" : "destructive"}
                    >
                      {item.status}
                    </Badge>
                  </div>
                  {item.combined_url ? (
                    <div className="flex min-h-[140px] items-center justify-center overflow-hidden rounded-md border bg-muted/10 p-2">
                      <img
                        src={fileUrl(item.combined_url)}
                        alt={`Segmentation ${item.detection_id}`}
                        className="mx-auto block h-auto max-h-[300px] w-auto max-w-full rounded object-contain"
                      />
                    </div>
                  ) : (
                    <div className="flex min-h-[140px] items-center justify-center rounded-md border bg-muted/10 px-3 text-center text-xs text-muted-foreground">
                      {item.reason ?? "Segmentation failed"}
                    </div>
                  )}
                  {item.measurement && (
                    <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 text-sm">
                      {metricRows(item).map((row) => (
                        <div key={row.label} className="contents">
                          <dt className="text-muted-foreground">{row.label}</dt>
                          <dd className="text-right">{row.value}</dd>
                        </div>
                      ))}
                    </dl>
                  )}
                </div>
              ))}
            </div>

            {successes.length > 0 && (
              <div className="flex justify-end">
                <Button type="button" onClick={onNext}>
                  <IconArrowRight /> Continue to results
                </Button>
              </div>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
}

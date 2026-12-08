import { useEffect, useState } from "react";
import type { AnalysisSummary } from "../types";
import { api, fileUrl } from "../services/api";
import { formatDate } from "../lib/format";
import { Badge, type BadgeVariant } from "./ui/badge";
import { Button } from "./ui/button";
import { Card, CardContent } from "./ui/card";
import { Spinner } from "./ui/spinner";
import { IconHistory, IconPlus, IconTrash } from "./icons";

interface Props {
  onOpen: (analysisId: string) => void;
  onNew: () => void;
  onError: (error: unknown) => void;
  refreshToken?: number;
}

function statusBadge(status: string): BadgeVariant {
  switch (status) {
    case "completed":
      return "success";
    case "detected":
    case "segmented":
      return "info";
    case "uploaded":
      return "secondary";
    default:
      return "warning";
  }
}

export function AnalysisList({ onOpen, onNew, onError, refreshToken }: Props) {
  const [analyses, setAnalyses] = useState<AnalysisSummary[] | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .listAnalyses()
      .then((response) => {
        if (active) setAnalyses(response.analyses);
      })
      .catch((error) => {
        onError(error);
        if (active) setAnalyses([]);
      });
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [refreshToken]);

  const remove = async (item: AnalysisSummary) => {
    const confirmed = window.confirm(
      `Delete the analysis of "${item.original_filename}"? This removes its stored images and reports.`,
    );
    if (!confirmed) return;
    setBusyId(item.analysis_id);
    try {
      await api.deleteAnalysis(item.analysis_id);
      setAnalyses((current) =>
        current ? current.filter((entry) => entry.analysis_id !== item.analysis_id) : current,
      );
    } catch (error) {
      onError(error);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <Card>
      <CardContent className="p-4 sm:p-5">
        {analyses === null ? (
          <div className="flex items-center gap-2 p-6 text-sm text-muted-foreground">
            <Spinner /> Loading analyses…
          </div>
        ) : analyses.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-4 py-14 text-center">
            <div className="mb-3 grid h-12 w-12 place-items-center rounded-full bg-muted text-muted-foreground">
              <IconHistory width={24} height={24} />
            </div>
            <h3 className="text-sm font-semibold">No analyses yet</h3>
            <p className="mt-1 max-w-sm text-xs leading-relaxed text-muted-foreground">
              Upload a road image to run the full detection and measurement pipeline.
            </p>
            <Button type="button" className="mt-4" onClick={onNew}>
              <IconPlus /> Start the first analysis
            </Button>
          </div>
        ) : (
          <div className="grid gap-3 md:grid-cols-2 xl:grid-cols-3">
            {analyses.map((item) => (
              <div key={item.analysis_id} className="overflow-hidden rounded-lg border bg-card">
                <button
                  type="button"
                  className="group relative flex h-36 w-full items-center justify-center overflow-hidden bg-muted/30"
                  onClick={() => onOpen(item.analysis_id)}
                  title="Open analysis"
                >
                  <img
                    src={fileUrl(item.bev_url ?? item.original_url)}
                    alt={item.original_filename}
                    loading="lazy"
                    className="h-full w-full object-cover transition-transform duration-200 group-hover:scale-[1.02]"
                  />
                </button>
                <div className="space-y-2.5 p-3">
                  <div className="flex items-start justify-between gap-2">
                    <strong
                      className="min-w-0 truncate text-sm font-semibold"
                      title={item.original_filename}
                    >
                      {item.original_filename}
                    </strong>
                    <Badge variant={statusBadge(item.status)}>{item.status}</Badge>
                  </div>
                  <div className="text-[11px] text-muted-foreground">
                    {formatDate(item.created_at)}
                  </div>
                  <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                    <dt className="text-muted-foreground">Homography</dt>
                    <dd className="truncate text-right">{item.homography_method ?? "—"}</dd>
                    <dt className="text-muted-foreground">Model</dt>
                    <dd className="truncate text-right">{item.model ?? "—"}</dd>
                    <dt className="text-muted-foreground">Detections</dt>
                    <dd className="text-right">{item.detection_count ?? "—"}</dd>
                    <dt className="text-muted-foreground">Segmented</dt>
                    <dd className="text-right">{item.segmentation_successes ?? "—"}</dd>
                    <dt className="text-muted-foreground">Calibration</dt>
                    <dd className="text-right">{item.calibration_status ?? "—"}</dd>
                  </dl>
                  <div className="flex items-center justify-between gap-2 border-t pt-2">
                    <Button
                      type="button"
                      variant="secondary"
                      size="sm"
                      onClick={() => onOpen(item.analysis_id)}
                    >
                      Open
                    </Button>
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      onClick={() => remove(item)}
                      disabled={busyId === item.analysis_id}
                    >
                      <IconTrash /> Delete
                    </Button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        )}
      </CardContent>
    </Card>
  );
}

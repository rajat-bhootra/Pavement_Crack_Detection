import { useEffect, useState } from "react";
import type { Health, ModelSummary } from "../types";
import { api } from "../services/api";
import { formatNumber } from "../lib/format";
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
import { IconCpu, IconCube, IconLayers, IconReset } from "./icons";

interface Props {
  health: Health | null;
  onError: (error: unknown) => void;
}

export function ModelInfoView({ health, onError }: Props) {
  const [models, setModels] = useState<ModelSummary[] | null>(null);
  const [defaultModel, setDefaultModel] = useState<string>("");

  const load = () => {
    api
      .listModels()
      .then((response) => {
        setModels(response.models);
        setDefaultModel(response.default);
      })
      .catch((error) => {
        onError(error);
        setModels([]);
      });
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const available = (models ?? []).filter((model) => model.has_checkpoint);
  const missing = (models ?? []).filter((model) => !model.has_checkpoint);
  const defaultModelName =
    models?.find((model) => model.id === defaultModel)?.name ?? defaultModel;

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader>
          <div className="space-y-1">
            <CardTitle>Runtime status</CardTitle>
            <CardDescription>
              Live device, CUDA and segmentation model information from the backend.
            </CardDescription>
          </div>
          <Button type="button" variant="secondary" size="sm" onClick={load}>
            <IconReset /> Refresh
          </Button>
        </CardHeader>
        <CardContent>
          <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
                <IconCpu width={13} height={13} /> Device
              </span>
              <strong className="mt-1 block text-sm">
                {health?.device.device_description ?? "Unavailable"}
              </strong>
              <span className="text-[11px] text-muted-foreground">
                Selected: {health?.device.selected_device ?? "—"} · torch{" "}
                {health?.device.torch_version ?? "—"}
              </span>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="text-[11px] text-muted-foreground">CUDA</span>
              <strong className="mt-1 block text-sm">
                {health?.device.cuda_available ? "Available" : "Unavailable"}
              </strong>
              <span className="text-[11px] text-muted-foreground">
                {health?.device.cuda_available
                  ? `CUDA ${health.device.cuda_version ?? "—"}${
                      health.device.gpu_name ? ` · ${health.device.gpu_name}` : ""
                    }`
                  : "Running on CPU"}
              </span>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
                <IconLayers width={13} height={13} /> MobileSAM
              </span>
              <strong className="mt-1 block text-sm">
                {health?.sam.loaded
                  ? "Loaded"
                  : health?.sam.checkpoint_present
                    ? "Ready"
                    : "Missing"}
              </strong>
              <span className="text-[11px] text-muted-foreground">
                {health?.sam.model_type ?? "vit_t"} ·{" "}
                {health?.sam.checkpoint_present ? "checkpoint present" : "no checkpoint"}
              </span>
            </div>
            <div className="rounded-lg border bg-muted/20 p-3">
              <span className="flex items-center gap-1 text-[11px] text-muted-foreground">
                <IconCube width={13} height={13} /> Models
              </span>
              <strong className="mt-1 block text-sm">
                {health?.models.available ?? available.length}
              </strong>
              <span className="text-[11px] text-muted-foreground">
                {health?.models.count ?? models?.length ?? 0} directories · default{" "}
                {defaultModelName || health?.models.default || "—"}
              </span>
            </div>
          </div>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="space-y-1">
            <CardTitle>YOLO checkpoints</CardTitle>
            <CardDescription>
              Only models with a best.pt or last.pt can run. One model is kept in GPU
              memory at a time.
            </CardDescription>
          </div>
          <Badge variant="success">{available.length} available</Badge>
        </CardHeader>
        <CardContent className="space-y-4">
          {models === null ? (
            <div className="flex items-center gap-2 text-sm text-muted-foreground">
              <Spinner /> Discovering checkpoints…
            </div>
          ) : available.length === 0 ? (
            <Alert variant="destructive">
              <AlertDescription>No usable YOLO checkpoints were found.</AlertDescription>
            </Alert>
          ) : (
            <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-3">
              {available.map((model) => (
                <div key={model.id} className="space-y-2 rounded-lg border p-3">
                  <div className="flex items-start justify-between gap-2">
                    <strong className="min-w-0 truncate text-sm" title={model.id}>
                      {model.name}
                    </strong>
                    {model.is_default && <Badge variant="info">default</Badge>}
                  </div>
                  <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs">
                    <dt className="text-muted-foreground">Checkpoint</dt>
                    <dd className="truncate text-right font-mono text-[11px]">
                      {model.checkpoint_file ?? "—"}
                    </dd>
                    <dt className="text-muted-foreground">Training size</dt>
                    <dd className="text-right">{model.imgsz ?? "—"} px</dd>
                    <dt className="text-muted-foreground">Epochs</dt>
                    <dd className="text-right">{model.epochs ?? "—"}</dd>
                    <dt className="text-muted-foreground">Best mAP50-95</dt>
                    <dd className="text-right">{formatNumber(model.val_map50_95, 3)}</dd>
                  </dl>
                </div>
              ))}
            </div>
          )}

          {missing.length > 0 && (
            <Alert variant="info">
              <AlertDescription>
                {missing.length} training director{missing.length === 1 ? "y" : "ies"} have
                no checkpoint and are hidden from detection:{" "}
                <span className="font-mono text-[11px]">
                  {missing
                    .slice(0, 6)
                    .map((model) => model.name)
                    .join(", ")}
                  {missing.length > 6 ? ", …" : ""}
                </span>
              </AlertDescription>
            </Alert>
          )}
        </CardContent>
      </Card>
    </div>
  );
}

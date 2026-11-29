import type {
  Analysis,
  AnalysisSummary,
  AutomaticResult,
  DetectionRecord,
  Health,
  HomographyResponse,
  ModelInfo,
  ModelSummary,
  Point,
  Results,
  SegmentationRecord,
  Settings,
  SettingsResponse,
} from "../types";

const BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "";

export class ApiError extends Error {
  code: string;
  details: unknown;
  status: number;

  constructor(message: string, code: string, status: number, details: unknown) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
    this.details = details;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch (error) {
    throw new ApiError(
      "Cannot reach the backend. Is the FastAPI server running on port 8000?",
      "network_error",
      0,
      error,
    );
  }
  if (!response.ok) {
    let payload: any = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    const error = payload?.error;
    throw new ApiError(
      error?.message ?? `Request failed with status ${response.status}`,
      error?.code ?? "http_error",
      response.status,
      error?.details ?? payload,
    );
  }
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

function jsonInit(method: string, body: unknown): RequestInit {
  return {
    method,
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
}

export interface ManualHomographyBody {
  points: Point[];
  physical_width_m?: number | null;
  physical_length_m?: number | null;
  output_width?: number | null;
  output_height?: number | null;
}

export interface AutomaticBody {
  force?: boolean;
  physical_width_m?: number | null;
  physical_length_m?: number | null;
  output_width?: number | null;
  output_height?: number | null;
  roi_top?: number;
  contrast?: number;
  s_max?: number;
  v_min?: number;
  dash_index?: number;
  inset?: number;
  max_asym?: number;
}

export interface DetectionBody {
  model?: string;
  confidence: number;
  iou: number;
  imgsz: number;
  classes?: number[] | null;
  device?: string;
}

export interface SegmentationBody {
  detection_ids?: number[] | null;
  device?: string;
}

export const api = {
  health: () => request<Health>("/api/health"),
  listModels: () => request<{ models: ModelSummary[]; default: string }>("/api/models"),
  modelInfo: (id: string) => request<ModelInfo>(`/api/models/${encodeURIComponent(id)}`),
  getSettings: () => request<SettingsResponse>("/api/settings"),
  updateSettings: (settings: Partial<Settings>) =>
    request<{ settings: Settings }>("/api/settings", jsonInit("POST", settings)),

  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Analysis>("/api/upload", { method: "POST", body: form });
  },

  listAnalyses: () => request<{ analyses: AnalysisSummary[] }>("/api/analyses"),
  getAnalysis: (id: string) => request<Analysis>(`/api/analysis/${id}`),
  deleteAnalysis: (id: string) =>
    request<{ deleted: boolean }>(`/api/analysis/${id}`, { method: "DELETE" }),

  automatic: (id: string, body: AutomaticBody) =>
    request<AutomaticResult>(
      `/api/analysis/${id}/homography/automatic`,
      jsonInit("POST", body),
    ),
  manual: (id: string, body: ManualHomographyBody) =>
    request<HomographyResponse>(
      `/api/analysis/${id}/homography/manual`,
      jsonInit("POST", body),
    ),
  detect: (id: string, body: DetectionBody) =>
    request<{ analysis_id: string; detection: DetectionRecord }>(
      `/api/analysis/${id}/detection`,
      jsonInit("POST", body),
    ),
  segment: (id: string, body: SegmentationBody) =>
    request<{ analysis_id: string; segmentation: SegmentationRecord }>(
      `/api/analysis/${id}/segmentation`,
      jsonInit("POST", body),
    ),
  buildResults: (id: string) =>
    request<Results>(`/api/analysis/${id}/measurement`, { method: "POST" }),
  getResults: (id: string) => request<Results>(`/api/analysis/${id}/results`),
};

export function fileUrl(path: string | null | undefined): string {
  if (!path) return "";
  if (path.startsWith("http")) return path;
  return `${BASE}${path}`;
}

export function reportUrl(analysisId: string, format: "csv" | "json"): string {
  return `${BASE}/api/analysis/${analysisId}/report/${format}`;
}

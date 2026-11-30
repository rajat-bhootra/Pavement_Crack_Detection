export interface Point {
  x: number;
  y: number;
}

export interface Detection {
  detection_id: number;
  class_id: number;
  class_name: string;
  confidence: number;
  box_xyxy: number[];
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  yolo_bbox_width_px: number;
  yolo_bbox_height_px: number;
}

export interface LaneSideInfo {
  type: string | null;
  run_count: number;
  runs: number[][];
}

export interface LaneGuide {
  status?: string;
  confidence?: number | null;
  failure_reason?: string | null;
  left_line?: LaneSideInfo | null;
  right_line?: LaneSideInfo | null;
  mirrored_side?: string | null;
  y_top?: number;
  y_bot?: number;
  dash_index?: number;
  inset?: number;
  roi_top?: number;
  contrast?: number;
  s_max?: number;
  v_min?: number;
  max_asym?: number;
}

export interface Homography {
  method: "manual" | "automatic";
  status: string;
  corners: number[][] | null;
  preview_url: string | null;
  bev_url: string | null;
  bev_width: number | null;
  bev_height: number | null;
  matrix: number[][] | null;
  source_area_px?: number;
  source_area_ratio?: number;
  physical_width_m: number | null;
  physical_length_m: number | null;
  scale_x_m_per_px: number | null;
  scale_y_m_per_px: number | null;
  calibration_status: "calibrated" | "partial" | "not_calibrated";
  confidence: number | null;
  notes: string[];
  automatic?: {
    status: string;
    reason: string | null;
    preview_url: string;
    mask_url?: string | null;
    debug_url?: string | null;
    guide?: LaneGuide;
  } | null;
}

export interface DetectionRecord {
  model: string;
  model_display_name: string;
  confidence: number;
  iou: number;
  imgsz: number;
  classes: number[] | null;
  device: string;
  device_description: string;
  count: number;
  has_detections: boolean;
  inference_time_s: number;
  annotated_url: string;
  bev_url: string | null;
  detections: Detection[];
  message: string | null;
}

export interface Emphasis {
  family: string;
  primary: string[];
  length_meaningful: boolean;
  note: string;
}

export interface Validation {
  status: string;
  warnings: string[];
  checks: Record<string, number>;
}

export interface Measurement {
  mask_is_empty?: boolean;
  mask_area_px?: number;
  bbox_width_px?: number;
  bbox_height_px?: number;
  contour_perimeter_px?: number;
  connected_components?: number;
  coverage_ratio_in_yolo_box?: number;
  mask_in_box_ratio?: number;
  skeleton_length_px?: number;
  network_length_px?: number;
  pruned_network_length_px?: number;
  main_path_length_px?: number;
  main_path_pixels?: number;
  endpoint_count?: number;
  junction_pixels?: number;
  branch_count?: number;
  branch_prune_threshold_px?: number;
  width_skeleton_pixels?: number;
  mean_width_px?: number | null;
  median_width_px?: number | null;
  max_width_px?: number | null;
  min_width_px?: number | null;
  p95_width_px?: number | null;
  equivalent_diameter_px?: number;
  calibration_status?: string;
  physical_length_m?: number | null;
  physical_length_mm?: number | null;
  physical_main_path_m?: number | null;
  physical_main_path_mm?: number | null;
  physical_network_length_m?: number | null;
  physical_pruned_network_length_m?: number | null;
  physical_mean_width_mm?: number | null;
  physical_median_width_mm?: number | null;
  physical_max_width_mm?: number | null;
  physical_min_width_mm?: number | null;
  physical_p95_width_mm?: number | null;
  physical_trimmed_mean_width_mm?: number | null;
  physical_area_m2?: number | null;
  physical_bbox_width_m?: number | null;
  physical_bbox_height_m?: number | null;
  measurement_notes?: string;
  validation?: Validation;
  emphasis?: Emphasis;
  calibration?: {
    status: string;
    scale_x_m_per_px: number | null;
    scale_y_m_per_px: number | null;
    notes: string[];
  };
}

export interface SegmentationItem {
  detection_id: number;
  class_id: number;
  class_name: string;
  confidence: number;
  box_xyxy: number[];
  yolo_bbox_width_px: number | null;
  yolo_bbox_height_px: number | null;
  status: "success" | "failed";
  reason: string | null;
  predicted_score: number | null;
  selection_score: number | null;
  selected_index: number | null;
  candidate_count: number | null;
  warnings: string[];
  candidates: Record<string, unknown>[];
  mask_url: string | null;
  original_mask_url: string | null;
  processed_mask_url: string | null;
  original_mask_area_px?: number | null;
  processed_mask_area_px?: number | null;
  skeleton_url: string | null;
  pruned_skeleton_url: string | null;
  main_path_url: string | null;
  diagnostic_overlay_url: string | null;
  skeleton_overlay_url: string | null;
  overlay_url: string | null;
  combined_url: string | null;
  measurement: Measurement | null;
}

export interface SegmentationRecord {
  status: string;
  device: string;
  device_description: string;
  checkpoint: string;
  sam_time_s: number;
  attempted: number;
  successes: number;
  failures: number;
  overview_url: string | null;
  items: SegmentationItem[];
  measurement_summary: Record<string, number | null>;
}

export interface ResultsSummary {
  original_filename: string;
  homography_method: string;
  automatic_confidence: number | null;
  model: string;
  detection_count: number;
  segmentation_attempted: number;
  segmentation_successes: number;
  segmentation_failures: number;
  calibration_status: string;
  scale_x_m_per_px: number | null;
  scale_y_m_per_px: number | null;
  physical_width_m: number | null;
  physical_length_m: number | null;
  bev_width: number | null;
  bev_height: number | null;
  total_processing_s: number;
  measurement_summary: Record<string, number | null>;
}

export interface Results {
  summary: ResultsSummary;
  visualizations: {
    original_url: string | null;
    homography_preview_url: string | null;
    bev_url: string | null;
    yolo_url: string | null;
    sam_overview_url: string | null;
    items: SegmentationItem[];
  };
  rows: SegmentationItem[];
  reports: { csv_url: string; json_url: string };
}

export interface Analysis {
  analysis_id: string;
  created_at: string;
  updated_at: string;
  status: string;
  original_filename: string;
  original_ext: string;
  image_width: number;
  image_height: number;
  original_url: string;
  homography: Homography | null;
  detection: DetectionRecord | null;
  segmentation: SegmentationRecord | null;
  results: Results | null;
  timings: Record<string, number>;
  notes: string[];
}

export interface AnalysisSummary {
  analysis_id: string;
  created_at: string;
  updated_at: string;
  status: string;
  original_filename: string;
  original_url: string;
  image_width: number;
  image_height: number;
  homography_method: string | null;
  model: string | null;
  detection_count: number | null;
  segmentation_successes: number | null;
  calibration_status: string | null;
  bev_url: string | null;
}

export interface ModelSummary {
  id: string;
  name: string;
  status: string;
  has_checkpoint: boolean;
  checkpoint_file: string | null;
  imgsz: number | null;
  epochs: number | null;
  val_map50_95: number | null;
  is_default: boolean;
}

export interface ModelInfo extends ModelSummary {
  architecture: string;
  task: string;
  num_classes: number;
  class_names: Record<string, string>;
}

export interface DeviceStatus {
  cuda_available: boolean;
  torch_version: string;
  cuda_version: string | null;
  selected_device: string;
  device_description: string;
  loaded_yolo_models: string[];
  gpu_name?: string;
  gpu_total_memory_gb?: number;
}

export interface SamStatus {
  checkpoint_present: boolean;
  checkpoint_file: string;
  model_type: string;
  loaded: boolean;
  selected_device: string;
  device_description: string;
}

export interface Health {
  status: string;
  application: string;
  device: DeviceStatus;
  sam: SamStatus;
  models: { count: number; available: number; default: string };
  loaded_yolo_models: string[];
  settings: Settings;
}

export interface Settings {
  default_model: string;
  confidence: number;
  iou: number;
  imgsz: number;
  device: string;
  output_width: number;
  output_height: number;
  max_upload_bytes: number;
  retention_days: number;
}

export interface SettingsResponse {
  settings: Settings;
  device: DeviceStatus;
  sam: SamStatus;
  models: ModelSummary[];
}

export interface AutomaticResult {
  analysis_id: string;
  status: string;
  confidence: number | null;
  reason: string | null;
  corners: number[][] | null;
  preview_url: string;
  mask_url?: string | null;
  debug_url?: string | null;
  bev_url: string | null;
  guide?: LaneGuide;
  can_apply_manually?: boolean;
}

export interface HomographyResponse {
  analysis_id: string;
  status: string;
  method: string;
  corners: number[][] | null;
  preview_url: string | null;
  bev_url: string | null;
  bev_width: number | null;
  bev_height: number | null;
  matrix: number[][] | null;
  scale_x_m_per_px: number | null;
  scale_y_m_per_px: number | null;
  physical_width_m: number | null;
  physical_length_m: number | null;
  calibration_status: string;
  confidence: number | null;
  notes: string[];
  guide?: LaneGuide;
  mask_url?: string | null;
  debug_url?: string | null;
  automatic?: {
    status: string;
    reason: string | null;
    preview_url: string;
    mask_url?: string | null;
    debug_url?: string | null;
    guide?: LaneGuide;
  } | null;
}

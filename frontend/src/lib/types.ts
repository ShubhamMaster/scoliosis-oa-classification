/**
 * API contract types.
 *
 * These mirror the payloads produced by `backend/app/ml/inference.py` and the
 * meta endpoints. Clinical constants (grade labels, thresholds, tones) are
 * never redeclared here — they arrive from the backend at runtime.
 */

export type Tone = 'normal' | 'mild' | 'moderate' | 'severe';
export type RegionCode = 'spine' | 'knee';

export interface GradeDefinition {
  index: number;
  code: string;
  label: string;
  short_label: string;
  tone: Tone;
  summary: string;
  radiographic_findings: string;
  recommendation: string;
  angle_min: number | null;
  angle_max: number | null;
}

export interface ScaleDefinition {
  key: string;
  name: string;
  body_region: RegionCode;
  condition: string;
  measurement: string;
  reference: string;
  grades: GradeDefinition[];
}

export interface ScalesResponse {
  regions: Array<{ code: RegionCode; label: string }>;
  scales: ScaleDefinition[];
}

export interface AppConfig {
  app_name: string;
  app_version: string;
  max_upload_bytes: number;
  accepted_mime_types: string[];
  image_size: number;
  low_confidence_threshold: number;
  router_min_confidence: number;
  gradcam_enabled: boolean;
  history_enabled: boolean;
}

export interface BranchInfo {
  key: string;
  backbone: string;
  num_classes: number;
  class_codes: string[];
  calibrated: boolean;
  checkpoint: string | null;
  trained_at: string | null;
  metrics: Record<string, unknown>;
  dataset: Record<string, unknown>;
  parameters: number;
  warm_latency_ms: number | null;
}

export interface ModelStatus {
  loaded: boolean;
  device: string;
  cuda_available: boolean;
  torch_version: string;
  image_size: number;
  load_seconds: number | null;
  any_calibrated: boolean;
  branches: Record<string, BranchInfo>;
  router: BranchInfo | null;
}

export interface ClassProbability {
  code: string;
  label: string;
  short_label: string;
  tone: Tone;
  probability: number;
}

export interface MidlinePoint {
  x: number;
  y: number;
}

export interface CobbResult {
  angle_deg: number;
  method: 'model' | 'geometric';
  model_angle_deg: number | null;
  geometric_angle_deg: number;
  geometric_confidence: number;
  angle_grade_code: string;
  angle_grade_label: string;
  midline: MidlinePoint[];
  apex: { x: number; y: number; deviation_px: number } | null;
}

export interface RegionOfInterest {
  x: number;
  y: number;
  width: number;
  height: number;
  intensity: number;
  area_fraction: number;
}

export interface ScanReport {
  scan_id: string;
  created_at: string;
  filename: string;
  saved?: boolean;
  region: {
    code: RegionCode;
    label: string;
    confidence: number;
    source: 'model' | 'user';
    calibrated: boolean;
    uncertain: boolean;
    distribution: Record<string, number>;
  };
  condition: {
    key: string;
    name: string;
    scale_name: string;
    measurement: string;
    reference: string;
  };
  prediction: {
    grade_index: number;
    grade_code: string;
    grade_label: string;
    short_label: string;
    tone: Tone;
    summary: string;
    radiographic_findings: string;
    recommendation: string;
    confidence: number;
    low_confidence: boolean;
    /**
     * Where the reported grade came from. `cobb_angle` means the spine
     * classifier was uncalibrated and the measured angle was used instead.
     */
    source: 'classifier' | 'cobb_angle';
    classifier_grade_code: string;
    classifier_confidence: number;
    entropy: number;
    margin: number;
    probabilities: ClassProbability[];
  };
  cobb: CobbResult | null;
  explainability: {
    enabled: boolean;
    method: string;
    target_layer: string;
    regions_of_interest: RegionOfInterest[];
  };
  images: {
    processed: string | null;
    heatmap: string | null;
    processed_url?: string | null;
    heatmap_url?: string | null;
    original_width: number;
    original_height: number;
    working_size: number;
    stored: Record<string, string>;
  };
  quality: {
    score: number;
    sharpness: number;
    contrast: number;
    brightness: number;
    notes: string[];
  };
  model: {
    backbone: string;
    calibrated: boolean;
    checkpoint: string | null;
    trained_at: string | null;
    metrics: Record<string, unknown>;
    parameters: number;
    device: string;
  };
  pipeline: {
    preprocess_stages: string[];
    timings_ms: Record<string, number>;
    total_ms: number;
  };
  notes: string[];
  disclaimer: string;
}

export interface ScanSummary {
  scan_id: string;
  created_at: string;
  filename: string;
  region: RegionCode;
  condition: string;
  grade_code: string;
  grade_label: string;
  tone: Tone;
  confidence: number;
  low_confidence: boolean;
  cobb_angle: number | null;
  quality_score: number;
  backbone: string;
  calibrated: boolean;
  total_ms: number;
  processed_image: string | null;
  heatmap_image: string | null;
}

export interface ScanListResponse {
  total: number;
  limit: number;
  offset: number;
  items: ScanSummary[];
}

export interface ScanStats {
  total: number;
  by_region: Record<string, number>;
  by_tone: Record<string, number>;
  by_grade: Record<string, number>;
  average_confidence: number | null;
  average_latency_ms: number | null;
  average_quality: number | null;
  low_confidence_count: number;
  flagged_count: number;
  latest: ScanSummary[];
}

export interface AnalyzeOptions {
  region?: RegionCode | null;
  explain?: boolean;
  save?: boolean;
  signal?: AbortSignal;
}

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
  image_size?: number;
  with_angle_head?: boolean;
  /** Present when several networks are soft-voted for this branch. */
  ensemble?: {
    name: string;
    description: string;
    size: number;
    members: Array<{ backbone: string; checkpoint: string | null }>;
    metrics: Record<string, unknown>;
  } | null;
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
  /** Learned spinal-column localiser that draws the spine markings. */
  spine_column?: {
    enabled: boolean;
    metrics?: Record<string, number | string | null>;
    parameters?: number;
  };
  /** Names what a rejected upload is. */
  describer?: {
    enabled: boolean;
    backbone?: string;
    classes?: string[];
    metrics?: Record<string, unknown>;
  };
  scope_gate?: {
    enabled: boolean;
    method?: string;
    bank_images?: number;
    groups?: Array<{ name: string; region: string; count: number }>;
    fitted_at?: string | null;
    calibration?: Record<string, { accept_rate?: number }>;
    validation?: { out_of_scope_images?: number; rejected?: number };
  };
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

/** Where the radiograph sits inside the square working image (all values 0-1). */
export interface ContentBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** A part of a rejected picture that could be analysed on its own. */
export interface CropSuggestion {
  box: ContentBox;
  region: RegionCode;
  label: string;
  score: number;
}

/** Spinal column located by the column network, in square-normalised coordinates. */
export interface SpineColumn {
  confidence: number;
  angle_deg: number | null;
  left_edge: MidlinePoint[];
  right_edge: MidlinePoint[];
  extent: [number, number] | null;
}

export interface CobbResult {
  angle_deg: number;
  method: 'model' | 'geometric';
  model_angle_deg: number | null;
  geometric_angle_deg: number;
  geometric_confidence: number;
  angle_grade_code: string;
  angle_grade_label: string;
  /** Probability of each band given the regressed angle and its validation error. */
  band_probabilities?: Array<{ code: string; short_label: string; probability: number }> | null;
  midline: MidlinePoint[];
  /** `column` = learned column network, `geometric` = brightness-based trace. */
  midline_source?: 'column' | 'geometric';
  column?: SpineColumn | null;
  apex: { x: number; y: number; deviation_px: number } | null;
}

/** Real-radiograph spine screening (normal / scoliosis / spondylolisthesis). */
export interface SpineScreening {
  predicted_code: string;
  predicted_label: string;
  tone: Tone;
  confidence: number;
  entropy: number;
  margin: number;
  probabilities: ClassProbability[];
  model: {
    backbone: string;
    calibrated: boolean;
    checkpoint: string | null;
    metrics: Record<string, unknown>;
    dataset: string | null;
  };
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
    source: 'classifier' | 'cobb_angle' | 'cobb_angle_model';
    classifier_grade_code: string;
    classifier_confidence: number;
    entropy: number;
    margin: number;
    probabilities: ClassProbability[];
  };
  /** Input scope gate result; null when no gate is installed. */
  scope?: {
    accepted: boolean;
    score: number;
    tolerance: number;
    nearest_group: string;
    nearest_region: RegionCode;
    ratios: Record<string, number>;
    colourfulness: number;
  } | null;
  cobb: CobbResult | null;
  /** The result in everyday words, for the patient. */
  plain_language?: {
    headline: string;
    points: Array<{ title: string; text: string }>;
    next_step: string;
    reminder: string;
  } | null;
  /** Display geometry that survives storage (the inline images do not). */
  display?: { content_box: ContentBox; working_size: number } | null;
  /** Coarser clinical outputs and the held-out accuracy of every output level. */
  clinical?: {
    group_code?: string;
    group_label?: string;
    tone?: Tone;
    group_probability?: number;
    groups?: Array<{ code: string; label: string; tone: Tone; grade_codes: string[]; probability: number }>;
    oa_present?: boolean;
    oa_probability?: number;
    held_out_accuracy: Record<string, number | null | undefined>;
  } | null;
  /** Present for spine scans when the detection network is installed. */
  spine_screening?: SpineScreening | null;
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
    /** Soft-vote details when the grade came from an ensemble of networks. */
    ensemble?: {
      name: string;
      size: number;
      description: string;
      metrics: Record<string, unknown>;
      /** Share of the networks that individually chose the reported grade. */
      agreement: number;
      single_model_grade_code: string;
      single_model_confidence: number;
    } | null;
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

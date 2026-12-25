export type Model = {
  id: string;
  task: string;
  weights: string | null;
  weights_cached: boolean | null;
  trained_labels?: string[] | null;
  packages: Record<string, string>;
  licence_note: string;
  runtime: string;
  available: boolean;
  version: string;
};
export type Media = {
  id: string;
  filename: string;
  width: number;
  height: number;
  duration: number | null;
  size_bytes: number;
};
export type Detection = {
  box: number[];
  score: number;
  label: string;
  track?: number;
};
type Frame = {
  time: number;
  detections: Detection[];
};
type Run = {
  model: string;
  mean_ms: number;
  median_ms: number;
  p95_ms: number;
  fps: number;
  cpu_seconds: number;
  peak_rss: number;
  samples: {
    pre_ms: number;
    inference_ms: number;
    post_ms: number;
    total_ms: number;
  }[];
  output: Result;
};
export type Result = {
  scores?:number[];
  threshold?:number;
  p95?:number;
  duration?: number;
  predictions?: {
    score: number;
    label: string;
  }[];
  detections?: Detection[];
  frames?: Frame[];
  unique?: number;
  counts?: Record<string, number>;
  tracks?: Record<string, {
    label: string;
    points: number[][];
  }>;
  runs?: Run[];
  platform?: string;
  score?: number;
  anomalous?: boolean;
  fraction?: number;
  regions?: {
    color: string;
    label: string;
    pixels: number;
  }[];
  pre_ms?: number;
  inference_ms?: number;
  post_ms?: number;
};
export type Job = {
  profile_id?:string;
  profile_version?:number;
  id: string;
  media_id: string;
  threshold: number;
  task: string;
  model_name: string;
  progress: number;
  status: string;
  state: string;
  end_to_end_ms?:number;
  duration_ms: number | null;
  result?: Result;
  created_at: string;
  error_message?: string;
  annotated_available: boolean;
};

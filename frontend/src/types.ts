export interface CandidateItem {
  label: string;
  confidence: number;
  rank?: number;
  arabic_label?: string | null;
  previous_rank?: number;
  current_rank?: number;
}

export interface Prediction {
  status:
    | 'DETECTED'
    | 'NOT_DETECTED'
    | 'ERROR'
    | 'NO_MODEL'
    | 'SEQUENCE_DIAGNOSTICS'
    | 'LANDMARK_DIAGNOSTICS'
    | 'SEGMENTATION_STATUS'
    | 'GESTURE_CONFIG_UPDATED';
  model_id?: string;
  label?: string | null;
  confidence?: number | null;
  timestamp?: number;
  error_message?: string | null;
  message?: string;
  mode?: 'automatic' | 'gesture';
  state?: string;
  event?: string | null;
  reason?: string | null;
  recorded_frames?: number;
  top_candidates?: CandidateItem[];
  extra?: Record<string, unknown>;
  diagnostics?: LivePredictionDiagnostics;
}

export interface LivePredictionDiagnostics {
  model_id: string;
  window_timestamp?: number;
  window_duration_seconds?: number | null;
  source_frame_count?: number;
  identical_consecutive_frames?: number;
  model_input_frame_count?: number | null;
  model_input_dimensions?: Record<string, unknown>;
  model_declared_input_spec?: {
    input_type: string;
    target_frames: number | null;
    spatial_size: number[] | null;
  } | null;
  inference_duration_ms?: number;
  camera?: {
    requested_send_fps?: number | null;
    camera_track_fps?: number | null;
    observed_client_media_fps?: number | null;
    observed_server_receive_fps?: number | null;
    camera_track_resolution?: { width: number | null; height: number | null };
    received_frame_resolution?: { width: number; height: number };
    aspect_ratio_preserved?: boolean | null;
  };
  temporal_resampling?: {
    applied?: boolean;
    method?: string;
    duplicates_possible?: boolean;
    interpolated?: boolean;
    model_preprocessing?: {
      performed?: boolean;
      method?: string;
      input_frame_count?: number;
      output_frame_count?: number;
      interpolated_features?: boolean;
      duplicate_video_frames?: boolean;
      reason?: string;
    };
  } | null;
  landmarks?: {
    observations?: number;
    extraction_result_frames?: number;
    detected_frames?: number;
    frames_with_hands?: number;
    frames_with_pose?: number;
    frames_with_face?: number;
    extraction_error_frames?: number;
  };
  landmark_smoothing?: {
    applied?: boolean;
    reason?: string;
    alpha?: number;
    smoothed_parts?: string[];
    mean_absolute_adjustment?: number | null;
    window_applied_frames?: number | null;
    window_mean_absolute_adjustment?: number | null;
    configuration?: {
      method: string;
      alpha?: number;
      min_cutoff?: number;
      beta?: number;
      derivative_cutoff?: number;
      coordinate_shapes_preserved: boolean;
      missing_parts_reused: boolean;
    };
  };
  motion_gate?: {
    enabled?: boolean;
    active?: boolean;
    state?: string;
    movement_score?: number | null;
    start_threshold?: number;
    stop_threshold?: number;
    reference_fps?: number;
    motion_threshold?: number;
    release_threshold?: number;
    inactivity_seconds?: number;
    inactivity_timeout_seconds?: number;
    inactive_for_seconds?: number | null;
    collected_frames?: number;
    consecutive_motion_frames?: number;
    start_frames?: number;
    transition?: string;
    reason?: string;
    inference_status?: string;
    should_infer?: boolean;
  };
  sequence_segment_id?: number;
  static_pose_bypass?: boolean;
  tracking?: {
    running_mode?: string;
    backend?: string | null;
    timestamp_ms?: number | null;
    timestamp_adjusted?: boolean;
  };
  raw_prediction?: {
    status?: string;
    label?: string | null;
    confidence?: number | null;
    top_candidates?: CandidateItem[];
    top_five_available?: boolean;
  } | null;
  raw_rejection_reason?: string | null;
  smoothed_prediction?: {
    status?: string;
    label?: string | null;
    confidence?: number | null;
  } | null;
  smoothing?: {
    suppressed?: boolean;
    reason?: string;
    votes?: number;
    required_votes?: number;
    confirmed_label?: string;
    confirmed_rank?: number;
    rank_consistency_score?: number;
    rank_consistency_scores?: Record<string, number>;
    rearmed_labels?: string[];
    top_five_available?: boolean;
    configuration?: {
      mode:
        | 'top5_consensus'
        | 'manual_top5_intersection'
        | 'same_rank_consensus'
        | 'rank_weighted_consensus'
        | 'confidence_threshold';
      confirmation_windows: number;
      confidence_threshold: number;
    };
  };
  confidence_threshold?: number | null;
  statistics?: {
    model?: Record<string, number>;
    stream?: Record<string, number>;
  };
}

export interface ModelInputSpec {
  input_type: string;
  min_frames: number;
  target_frames: number | null;
  spatial_size: [number, number] | null;
  extra_dims: Record<string, unknown>;
}

export interface ModelInfo {
  id: string;
  model_id?: string;
  version?: string;
  input_type?: string;
  data_type?: string;
  required_dependencies?: string[];
  recognition_task?: string;
  runtime_status?: string;
  name?: string;
  class: string;
  input?: string;
  supports_sliding_window?: boolean;
  sliding_window_enabled?: boolean;
  continuous_input?: string | null;
  supports_overlay?: boolean;
  landmarks?: string[];
  processing?: string[];
  window?: {
    fps?: number;
    window_seconds?: number;
    maximum_window_seconds?: number;
    early_boundary_enabled?: boolean;
    displacement?: number;
    stride?: number;
    jump_on_detection?: boolean;
    ignore_after_detection_frames?: number;
  };
  loaded?: boolean;
  status?: 'ready' | 'weights_missing' | string;
  checkpoint_exists?: boolean | null;
  failure_type?: string | null;
  load_duration_ms?: number | null;
  device?: string;
  architecture?: string | null;
  modality?: string | null;
  parameter_count?: string | null;
  datasets?: string[] | null;
  supported_operations?: Record<string, boolean> | null;
  error?: string | null;
  config?: Record<string, unknown>;
  input_spec?: ModelInputSpec | null;
}

import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Camera,
  Video,
  Upload,
  Eye,
  EyeOff,
  Play,
  Square,
  AlertCircle,
  CheckCircle,
  RefreshCw,
  Cpu,
  Layers,
  Sliders,
  CheckSquare,
  Square as SquareIcon,
  Volume2,
  Copy,
  Check,
  Trash2,
  Delete,
  FastForward,
  Activity,
  Sparkles,
  Settings2,
  BarChart3,
  Languages,
} from 'lucide-react';
import { CandidateItem, Prediction, ModelInfo } from './types';
import VideoLearningPage from './VideoLearningPage';
import EvaluationPage from './EvaluationPage';
import TTSControlPanel from './components/TTSControlPanel';
import KArSLToolsPage from './KArSLToolsPage';
import ttsService from './services/ttsService';
import './App.css';

// MediaPipe Hand landmark knuckle connections
const HAND_CONNECTIONS: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4],       // Thumb
  [0, 5], [5, 6], [6, 7], [7, 8],       // Index
  [0, 9], [9, 10], [10, 11], [11, 12],  // Middle
  [0, 13], [13, 14], [14, 15], [15, 16],// Ring
  [0, 17], [17, 18], [18, 19], [19, 20],// Pinky
  [5, 9], [9, 13], [13, 17],            // Palm knuckle connections
  [0, 5], [0, 17],                      // Palm base
];

// MediaPipe Pose landmark skeleton connections (Full Body & Head)
const POSE_CONNECTIONS: [number, number][] = [
  // Head & Facial features
  [0, 1], [1, 2], [2, 3], [3, 7],
  [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10], // Mouth
  // Shoulders & Torso
  [11, 12], // Shoulder line
  [11, 23], [12, 24], // Torso sides
  [23, 24], // Hip line
  // Left Arm
  [11, 13], [13, 15],
  // Right Arm
  [12, 14], [14, 16],
  // Left Leg
  [23, 25], [25, 27], [27, 29], [29, 31], [27, 31],
  // Right Leg
  [24, 26], [26, 28], [28, 30], [30, 32], [28, 32],
];

type BackendLandmarkFrame = {
  pose: number[][] | null;
  hands: Array<{ handedness: string; landmarks: number[][] }>;
  frame_width: number;
  frame_height: number;
};

type SequenceDiagnostics = {
  state?: string;
  movement_score?: number | null;
  start_threshold?: number;
  stop_threshold?: number;
  reference_fps?: number;
  inactive_for_seconds?: number;
  collected_frames?: number;
  inference_status?: string;
  reason?: string;
  transition?: string;
  stabilization?: {
    method?: string;
    min_cutoff?: number;
    beta?: number;
    derivative_cutoff?: number;
    applied?: boolean;
    outlier_count?: number;
  };
};

type GestureSegmentationStatus = {
  mode?: 'automatic' | 'gesture';
  state?: string;
  event?: string | null;
  reason?: string | null;
  recorded_frames?: number;
  elapsed_seconds?: number;
  max_recording_seconds?: number;
  tracking_failures?: number;
  max_tracking_failures?: number;
  handedness?: string | null;
};

type GestureSettings = {
  confirmation_frames: number;
  debounce_seconds: number;
  max_recording_seconds: number;
  thumb_extension_ratio: number;
  finger_extension_ratio: number;
  folded_finger_max_angle: number;
  extended_finger_min_angle: number;
  thumb_joint_min_angle: number;
};

export default function App() {
  // Top-Level Page Navigation
  const [currentPage, setCurrentPage] = useState<'recognition' | 'learning' | 'evaluation' | 'karsl'>('recognition');
  // Recognition Media Mode
  const [mediaMode, setMediaMode] = useState<'camera' | 'video'>('camera');

  // Camera state — Default to TRUE so full body tracking is on by default
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [showLandmarks, setShowLandmarks] = useState(true);
  const [inferenceOverlay, setInferenceOverlay] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  // Video Upload state
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadError, setUploadError] = useState<string | null>(null);

  // Recognition Results & Status
  const [predictions, setPredictions] = useState<Prediction[]>([]);
  const [noModelMessage, setNoModelMessage] = useState<string | null>(null);
  const [sessionId, setSessionId] = useState<string>('');
  const [modelCount, setModelCount] = useState<number>(0);

  // Model selector state
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [slidingWindowByModel, setSlidingWindowByModel] = useState<Record<string, boolean>>({});
  const [catalogIdFilter, setCatalogIdFilter] = useState('');
  const [catalogInputFilter, setCatalogInputFilter] = useState('all');
  const [catalogDataFilter, setCatalogDataFilter] = useState('all');
  const [catalogDeviceFilter, setCatalogDeviceFilter] = useState('all');
  const [catalogTaskFilter, setCatalogTaskFilter] = useState('all');
  const [catalogStatusFilter, setCatalogStatusFilter] = useState('all');
  // Empty set means all models; the backend selects one model by default.
  const [activeModelIds, setActiveModelIds] = useState<Set<string>>(new Set());
  const [isLoadingModels, setIsLoadingModels] = useState(false);
  const [modelSelectionError, setModelSelectionError] = useState<string | null>(null);
  const [windowModelId, setWindowModelId] = useState('karsl502');
  const [windowConfigError, setWindowConfigError] = useState<string | null>(null);

  // === Sliding Window & Adaptive Jump Variables ===
  const [windowSeconds, setWindowSeconds] = useState<number>(1.47);
  const [displacement, setDisplacement] = useState<number>(4);
  const [fps, setFps] = useState<number>(15);
  const [jumpOnDetection, setJumpOnDetection] = useState<boolean>(false);
  const [ignoreAfterDetectionFrames, setIgnoreAfterDetectionFrames] = useState<number>(0);
  const [karslRecognitionMode, setKarslRecognitionMode] = useState<'automatic' | 'characters' | 'words'>('automatic');
  const initialWindowConfig = useRef({
    modelId: 'karsl502',
    windowSeconds,
    displacement,
    fps,
    jumpOnDetection,
  });
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.35);
  const [predictionConfirmationMode, setPredictionConfirmationMode] = useState<
    | 'top5_consensus'
    | 'manual_top5_intersection'
    | 'same_rank_consensus'
    | 'rank_weighted_consensus'
    | 'confidence_threshold'
  >('top5_consensus');
  const [confirmationWindows, setConfirmationWindows] = useState<number>(2);
  const [landmarkSmoothingAlpha, setLandmarkSmoothingAlpha] = useState<number>(0.6);
  const [landmarkSmoothingEnabled, setLandmarkSmoothingEnabled] = useState(false);
  const [slidingStabilizationEnabled, setSlidingStabilizationEnabled] = useState(false);
  const [landmarkSmoothingMethod, setLandmarkSmoothingMethod] = useState<'ema' | 'one_euro'>('one_euro');
  const [landmarkMinCutoff, setLandmarkMinCutoff] = useState<number>(1.0);
  const [landmarkBeta, setLandmarkBeta] = useState<number>(0.007);
  const [landmarkDerivativeCutoff, setLandmarkDerivativeCutoff] = useState<number>(1.0);
  const [handVisibilityEnabled, setHandVisibilityEnabled] = useState(true);
  const [sequenceControllerEnabled, setSequenceControllerEnabled] = useState(true);
  const [gestureSegmentationEnabled, setGestureSegmentationEnabled] = useState(false);
  const [gestureSegmentationStatus, setGestureSegmentationStatus] =
    useState<GestureSegmentationStatus | null>(null);
  const [gestureSettings, setGestureSettings] = useState<GestureSettings>({
    confirmation_frames: 3,
    debounce_seconds: 0.5,
    max_recording_seconds: 10,
    thumb_extension_ratio: 0.55,
    finger_extension_ratio: 1.2,
    folded_finger_max_angle: 145,
    extended_finger_min_angle: 155,
    thumb_joint_min_angle: 145,
  });
  const [gestureConfigError, setGestureConfigError] = useState<string | null>(null);
  const [staticPoseRecognition, setStaticPoseRecognition] = useState(true);
  const [duplicatePredictionSuppression, setDuplicatePredictionSuppression] = useState(true);
  const [motionThreshold, setMotionThreshold] = useState<number>(0.001);
  const [motionStopThreshold, setMotionStopThreshold] = useState<number>(0.0005);
  const [motionInactivitySeconds, setMotionInactivitySeconds] = useState<number>(0.5);
  const [motionStartFrames, setMotionStartFrames] = useState<number>(2);
  const [sequenceDiagnostics, setSequenceDiagnostics] = useState<SequenceDiagnostics | null>(null);
  const [trackingDiagnostics, setTrackingDiagnostics] = useState<Record<string, unknown> | null>(null);
  const [accumulatorThresholdRejections, setAccumulatorThresholdRejections] = useState<number>(0);
  const latestDiagnostics = predictions.find((prediction) => prediction.diagnostics)?.diagnostics;
  const selectedWindowModel = models.find((model) => model.id === windowModelId);
  const supportsInputOverlay = selectedWindowModel?.supports_overlay ?? false;

  // === Live Detection Bar State ===
  const [latestDetection, setLatestDetection] = useState<{
    label: string;
    confidence: number;
    model_id: string;
    timestamp: number;
    status: 'VERIFIED' | 'SCANNING' | 'EVALUATING';
    votes?: number;
    required_votes?: number;
  } | null>(null);
  const [manualCandidateChoices, setManualCandidateChoices] = useState<
    Record<string, CandidateItem[]>
  >({});
  const [manualCandidateError, setManualCandidateError] = useState<string | null>(null);
  const [manualSelectionPendingModel, setManualSelectionPendingModel] = useState<string | null>(null);

  // === Arabic Text & Sentence Accumulator State ===
  const [accumulatedText, setAccumulatedText] = useState<string>('');
  const [backendSequenceText, setBackendSequenceText] = useState<string>('');
  const [isAccumulatorActive, setIsAccumulatorActive] = useState<boolean>(true);
  const [copied, setCopied] = useState<boolean>(false);
  const lastAddedSignRef = useRef<{
    label: string;
    sourceLabel: string;
    sequenceSegmentId: number;
    time: number;
  }>({ label: '', sourceLabel: '', sequenceSegmentId: -1, time: 0 });

  // === Gemini Semantic Decision Layer State ===
  const [geminiEnabled, setGeminiEnabled] = useState<boolean>(true);
  const [geminiStatus, setGeminiStatus] = useState<any>(null);
  const [isTestingGemini, setIsTestingGemini] = useState<boolean>(false);
  const [geminiTestMsg, setGeminiTestMsg] = useState<string | null>(null);
  const [latestGeminiEvaluation, setLatestGeminiEvaluation] = useState<{
    selected_candidate: string | null;
    confidence: number;
    reasoning: string;
    abstain: boolean;
    gemini_evaluated: boolean;
    latency_ms: number;
    vision_top?: string;
    gemini_error?: string;
  } | null>(null);

  const liveUiStateRef = useRef({
    predictions,
    accumulatedText,
    backendSequenceText,
    isAccumulatorActive,
    confidenceThreshold,
    predictionConfirmationMode,
    geminiEnabled,
  });
  useEffect(() => {
    liveUiStateRef.current = {
      predictions,
      accumulatedText,
      backendSequenceText,
      isAccumulatorActive,
      confidenceThreshold,
      predictionConfirmationMode,
      geminiEnabled,
    };
  }, [
    predictions,
    accumulatedText,
    backendSequenceText,
    isAccumulatorActive,
    confidenceThreshold,
    predictionConfirmationMode,
    geminiEnabled,
  ]);

  // Refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const offscreenCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const wsRef = useRef<WebSocket | null>(null);
  const segmentationModeRef = useRef<'automatic' | 'gesture'>('automatic');
  const gestureSettingsRef = useRef<GestureSettings>(gestureSettings);
  const streamRef = useRef<MediaStream | null>(null);
  const animFrameRef = useRef<number | null>(null);
  const unavailableModelErrorsRef = useRef<Set<string>>(new Set());

  const changeSegmentationMode = (enabled: boolean) => {
    const mode = enabled ? 'gesture' : 'automatic';
    segmentationModeRef.current = mode;
    setGestureSegmentationEnabled(enabled);
    setGestureSegmentationStatus({
      mode,
      state: enabled ? 'IDLE' : 'AUTOMATIC',
      event: 'switching',
    });
    const socket = wsRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'set_segmentation_mode', mode }));
    }
  };

  const changeGestureSetting = <K extends keyof GestureSettings,>(
    key: K,
    value: GestureSettings[K],
  ) => {
    const next = { ...gestureSettingsRef.current, [key]: value };
    gestureSettingsRef.current = next;
    setGestureSettings(next);
    setGestureConfigError(null);
    const socket = wsRef.current;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'set_gesture_config', config: next }));
    }
  };
  const backendLandmarksRef = useRef<BackendLandmarkFrame | null>(null);

  // Load newly selected models and synchronize the backend's effective selection.
  const pushActiveModels = useCallback(async (ids: Set<string>) => {
    setIsLoadingModels(true);
    setModelSelectionError(null);
    try {
      const response = await fetch('/api/models/active', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_ids: Array.from(ids) }),
      });
      const result = await response.json().catch(() => ({}));
      if (!response.ok) {
        const detail = result.detail;
        const loadErrors = Array.isArray(detail?.load_errors)
          ? detail.load_errors.map((item: { model_id?: string; error?: string }) =>
              `${item.model_id ?? 'Model'}: ${item.error ?? 'could not load'}`
            ).join(' · ')
          : '';
        throw new Error(
          typeof detail === 'string'
            ? detail
            : [detail?.message, loadErrors].filter(Boolean).join(' · ')
              || `Model selection failed (HTTP ${response.status}).`
        );
      }

      setActiveModelIds(new Set(result.active_model_ids ?? Array.from(ids)));
      const errors = Array.isArray(result.load_errors) ? result.load_errors : [];
      setModelSelectionError(
        errors.length
          ? errors.map((item: { model_id?: string; error?: string }) =>
              `${item.model_id ?? 'Model'}: ${item.error ?? 'could not load'}`
            ).join(' · ')
          : null
      );

      const modelsResponse = await fetch('/api/models');
      if (modelsResponse.ok) {
        const modelData = await modelsResponse.json();
        setModels(modelData.models ?? []);
      }
    } catch (error) {
      setModelSelectionError(
        error instanceof Error ? error.message : 'Model selection failed.'
      );
      try {
        const activeResponse = await fetch('/api/models/active');
        if (activeResponse.ok) {
          const activeData = await activeResponse.json();
          setActiveModelIds(new Set(activeData.active_model_ids ?? []));
        }
      } catch {
        setModelSelectionError('Could not synchronize the selected models with the backend.');
      }
    } finally {
      setIsLoadingModels(false);
    }
  }, []);

  // Sync window configuration to backend session
  const syncWindowConfig = useCallback(async (
    wSec: number,
    disp: number,
    targetFps: number,
    jump: boolean,
    ignoredFrames: number,
    sid: string,
    modelId: string,
    confidence: number = confidenceThreshold,
  ) => {
    // 1. Send via WebSocket if alive
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({
        type: 'config',
        model_id: modelId,
        window_seconds: wSec,
        displacement: disp,
        fps: targetFps,
        jump_on_detection: jump,
        ignore_after_detection_frames: ignoredFrames,
        confidence_threshold: confidence,
      }));
    }
    // 2. Also persist via REST endpoint if session exists
    if (sid) {
      try {
        const response = await fetch(`/api/recognition/config/${sid}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            model_id: modelId,
            window_seconds: wSec,
            displacement: disp,
            fps: targetFps,
            jump_on_detection: jump,
            ignore_after_detection_frames: ignoredFrames,
          }),
        });
        if (!response.ok) {
          const result = await response.json().catch(() => ({}));
          throw new Error(result.detail ?? `Window config update failed (HTTP ${response.status}).`);
        }
      } catch (error) {
        setWindowConfigError(error instanceof Error ? error.message : 'Window config update failed.');
      }
    }
  }, []);

  useEffect(() => {
    if (!sessionId || !windowModelId) return;
    if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({
        type: 'config',
        model_id: windowModelId,
        confidence_threshold: confidenceThreshold,
      }));
    }
    void fetch(`/api/recognition/config/${encodeURIComponent(sessionId)}`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        model_id: windowModelId,
        confidence_threshold: confidenceThreshold,
      }),
    }).catch(() => {
      setWindowConfigError('Could not update the backend confidence threshold.');
    });
  }, [confidenceThreshold, sessionId, windowModelId]);

  const handleKarslRecognitionMode = async (mode: 'automatic' | 'characters' | 'words') => {
    setKarslRecognitionMode(mode);
    try {
      const response = await fetch('/api/recognition/config/' + sessionId, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ model_id: 'karsl502', recognition_mode: mode }),
      });
      if (!response.ok) {
        const data = await response.json().catch(() => ({}));
        throw new Error(data.detail || 'Could not update KARSL recognition mode.');
      }
    } catch (error) {
      setWindowConfigError(error instanceof Error ? error.message : 'Recognition mode update failed.');
    }
  };

  // Update window params
  const handleUpdateWindowParam = (
    param: 'window_seconds' | 'displacement' | 'fps' | 'jump_on_detection' | 'ignore_after_detection_frames',
    val: any
  ) => {
    let nextSec = windowSeconds;
    let nextDisp = displacement;
    let nextFps = fps;
    let nextJump = jumpOnDetection;
    let nextIgnoredFrames = ignoreAfterDetectionFrames;

    if (param === 'window_seconds') {
      nextSec = Number(val);
      setWindowSeconds(nextSec);
    } else if (param === 'displacement') {
      nextDisp = Number(val);
      setDisplacement(nextDisp);
    } else if (param === 'fps') {
      nextFps = Number(val);
      setFps(nextFps);
    } else if (param === 'jump_on_detection') {
      nextJump = Boolean(val);
      setJumpOnDetection(nextJump);
    } else if (param === 'ignore_after_detection_frames') {
      nextIgnoredFrames = Math.min(300, Math.max(0, Math.round(Number(val) || 0)));
      setIgnoreAfterDetectionFrames(nextIgnoredFrames);
    }

    syncWindowConfig(
      nextSec,
      nextDisp,
      nextFps,
      nextJump,
      nextIgnoredFrames,
      sessionId,
      windowModelId
    );
  };

  const handleWindowModelChange = async (modelId: string) => {
    setWindowModelId(modelId);
    if (!models.find((model) => model.id === modelId)?.supports_overlay) {
      setInferenceOverlay(false);
    }
    setWindowConfigError(null);
    try {
      const response = await fetch(
        `/api/recognition/config?model_id=${encodeURIComponent(modelId)}&session_id=${encodeURIComponent(sessionId)}`
      );
      if (!response.ok) throw new Error(`Could not load ${modelId} window settings (HTTP ${response.status}).`);
      const config = await response.json();
      const nextFps = config.fps ?? 15;
      const nextSeconds = config.window_seconds ?? 1.07;
      const nextDisplacement = config.displacement ?? 4;
      const nextJump = config.jump_on_detection ?? false;
      const nextIgnoredFrames = config.ignore_after_detection_frames ?? 0;
      setFps(nextFps);
      setWindowSeconds(nextSeconds);
      setDisplacement(nextDisplacement);
      setJumpOnDetection(nextJump);
      setIgnoreAfterDetectionFrames(nextIgnoredFrames);
      if (modelId === 'karsl502') {
        const nextMode = config.recognition_mode;
        setKarslRecognitionMode(
          nextMode === 'characters' || nextMode === 'words' ? nextMode : 'automatic'
        );
      }
      syncWindowConfig(
        nextSeconds,
        nextDisplacement,
        nextFps,
        nextJump,
        nextIgnoredFrames,
        sessionId,
        modelId
      );
    } catch (error) {
      setWindowConfigError(error instanceof Error ? error.message : 'Could not load model window settings.');
    }
  };

  // Determine if a model is currently active
  const isModelActive = useCallback((id: string) => {
    return activeModelIds.size === 0 || activeModelIds.has(id);
  }, [activeModelIds]);

  // Toggle a single model active/inactive
  const toggleModel = useCallback((id: string) => {
    setActiveModelIds(prev => {
      let next: Set<string>;
      if (prev.size === 0) {
        // All were active: unchecking this one activates all other models
        next = new Set(models.map(m => m.id).filter(mid => mid !== id));
      } else if (prev.has(id)) {
        next = new Set(prev);
        next.delete(id);
      } else {
        next = new Set(prev);
        next.add(id);
        if (next.size === models.length) {
          next = new Set();
        }
      }
      pushActiveModels(next);
      return next;
    });
  }, [models, pushActiveModels]);

  // Solo select a single model
  const selectOnlyModel = useCallback((id: string) => {
    const next = new Set([id]);
    setActiveModelIds(next);
    pushActiveModels(next);
  }, [pushActiveModels]);

  // Select all models
  const selectAllModels = useCallback(() => {
    const empty = new Set<string>();
    setActiveModelIds(empty);
    pushActiveModels(empty);
  }, [pushActiveModels]);

  // Check health and loaded models on load
  const checkModels = useCallback(async () => {
    try {
      const res = await fetch('/api/models');
      if (res.ok) {
        const data = await res.json();
        setModelCount(data.count || 0);
        setModels(data.models || []);
        setSlidingWindowByModel((previous) => {
          const next: Record<string, boolean> = {};
          for (const model of (data.models || []) as ModelInfo[]) {
            if (!model.supports_sliding_window) continue;
            next[model.id] = previous[model.id] ?? (model.sliding_window_enabled !== false);
          }
          return next;
        });
        setWindowModelId((current) =>
          (data.models || []).some((model: ModelInfo) => model.id === current)
            ? current
            : (data.models?.[0]?.id ?? '')
        );
        const activeResponse = await fetch('/api/models/active');
        if (activeResponse.ok) {
          const activeData = await activeResponse.json();
          setActiveModelIds(new Set(activeData.active_model_ids ?? []));
        }
        if (data.count === 0) {
          setNoModelMessage('No model yet trained.');
        } else {
          setNoModelMessage(null);
        }
      }
    } catch {
      setNoModelMessage('No model yet trained.');
    }
  }, []);

  // Gemini configuration and evaluation handlers
  const fetchGeminiConfig = useCallback(async () => {
    try {
      const res = await fetch('/api/gemini/config');
      if (res.ok) {
        const d = await res.json();
        setGeminiStatus(d);
        setGeminiEnabled(Boolean(d.enabled));
      }
    } catch {
      // Backend handles fallback
    }
  }, []);

  const handleToggleGemini = async (enabled: boolean) => {
    setGeminiEnabled(enabled);
    try {
      const res = await fetch('/api/gemini/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled }),
      });
      if (res.ok) {
        const d = await res.json();
        setGeminiStatus(d.config);
      } else {
        throw new Error(`Gemini configuration update failed (HTTP ${res.status}).`);
      }
    } catch (err) {
      setGeminiEnabled(!enabled);
      setGeminiTestMsg(err instanceof Error ? err.message : 'Gemini configuration update failed.');
    }
  };

  const handleTestGemini = async () => {
    setIsTestingGemini(true);
    setGeminiTestMsg(null);
    try {
      const res = await fetch('/api/gemini/test-connection', { method: 'POST' });
      const d = await res.json();
      setGeminiTestMsg(d.message || (res.ok && d.success ? 'Connected successfully!' : `Connection failed (HTTP ${res.status}).`));
      await fetchGeminiConfig();
    } catch (err: any) {
      setGeminiTestMsg(`Error: ${err.message || 'Connection test failed.'}`);
    } finally {
      setIsTestingGemini(false);
    }
  };

  const triggerGeminiEvaluation = useCallback(
    async (candidates: any[], visionTop: string, modelId: string) => {
      if (!candidates || candidates.length === 0) return;
      try {
        const { accumulatedText, backendSequenceText, predictions } = liveUiStateRef.current;
        const res = await fetch('/api/gemini/evaluate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            candidates,
            sentence_context: accumulatedText || backendSequenceText || '',
            recent_predictions: predictions.slice(0, 5).map((p) => p.label).filter(Boolean),
            model_id: modelId,
          }),
        });
        if (res.ok) {
          const d = await res.json();
          setLatestGeminiEvaluation({
            ...d,
            vision_top: visionTop,
          });
        }
      } catch (err) {
        console.warn('Gemini evaluation request failed:', err);
      }
    },
    []
  );

  useEffect(() => {
    checkModels();
    fetchGeminiConfig();
    // Initialize session ID & load backend-declared window defaults (no hardcoding)
    Promise.all([
      fetch('/api/sessions', { method: 'POST' }).then(res => res.json()),
      fetch(`/api/recognition/config?model_id=${encodeURIComponent(initialWindowConfig.current.modelId)}`)
        .then(res => (res.ok ? res.json() : null))
        .catch(() => null),
    ])
      .then(([sessData, cfgData]) => {
        setSessionId(sessData.session_id);
        const defaults = initialWindowConfig.current;
        const wSec = cfgData?.window_seconds ?? defaults.windowSeconds;
        const disp = cfgData?.displacement ?? defaults.displacement;
        const tFps = cfgData?.fps ?? defaults.fps;
        const jump = cfgData?.jump_on_detection ?? defaults.jumpOnDetection;
        const ignoredFrames = cfgData?.ignore_after_detection_frames ?? 0;
        if (cfgData) {
          setWindowSeconds(wSec);
          setDisplacement(disp);
          setFps(tFps);
          setJumpOnDetection(jump);
          setIgnoreAfterDetectionFrames(ignoredFrames);
        }
        syncWindowConfig(
          wSec,
          disp,
          tFps,
          jump,
          ignoredFrames,
          sessData.session_id,
          defaults.modelId
        );
      })
      .catch(() => {
        const fallback = `sess_${Math.random().toString(36).substring(2, 10)}`;
        setSessionId(fallback);
      });
  }, [checkModels, fetchGeminiConfig, syncWindowConfig]);

  useEffect(() => {
    const handleModelsUpdated = () => {
      void checkModels();
    };
    window.addEventListener('models-updated', handleModelsUpdated);
    return () => window.removeEventListener('models-updated', handleModelsUpdated);
  }, [checkModels]);

  // Draw the same backend-tracked landmarks consumed by the inference pipeline.
  const processFrame = useCallback(() => {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !isCameraActive || video.readyState < 2) {
      animFrameRef.current = requestAnimationFrame(processFrame);
      return;
    }

    if (canvas && (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)) {
      canvas.width = video.videoWidth || 640;
      canvas.height = video.videoHeight || 480;
    }

    const ctx = canvas?.getContext('2d');

    if (ctx && canvas) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      if (showLandmarks) {
        const backendLandmarks = backendLandmarksRef.current;
        const pose = backendLandmarks?.pose;
        if (pose) {
          ctx.strokeStyle = '#06b6d4';
          ctx.lineWidth = 2.5;
          for (const [start, end] of POSE_CONNECTIONS) {
            const p1 = pose[start];
            const p2 = pose[end];
            if (p1 && p2) {
              ctx.beginPath();
              ctx.moveTo(p1[0] * canvas.width, p1[1] * canvas.height);
              ctx.lineTo(p2[0] * canvas.width, p2[1] * canvas.height);
              ctx.stroke();
            }
          }
          for (const point of pose) {
            if (!point) continue;
            ctx.beginPath();
            ctx.arc(point[0] * canvas.width, point[1] * canvas.height, 4, 0, 2 * Math.PI);
            ctx.fillStyle = '#10b981';
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }

        for (const hand of backendLandmarks?.hands ?? []) {
          const landmarks = hand.landmarks;
          ctx.strokeStyle = '#f59e0b';
          ctx.lineWidth = 2;
          for (const [start, end] of HAND_CONNECTIONS) {
            const p1 = landmarks[start];
            const p2 = landmarks[end];
            if (p1 && p2) {
              ctx.beginPath();
              ctx.moveTo(p1[0] * canvas.width, p1[1] * canvas.height);
              ctx.lineTo(p2[0] * canvas.width, p2[1] * canvas.height);
              ctx.stroke();
            }
          }
          for (let idx = 0; idx < landmarks.length; idx++) {
            const point = landmarks[idx];
            ctx.beginPath();
            ctx.arc(point[0] * canvas.width, point[1] * canvas.height, 4, 0, 2 * Math.PI);
            ctx.fillStyle = idx % 4 === 0 ? '#ec4899' : '#eab308';
            ctx.fill();
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1;
            ctx.stroke();
          }
        }
      }
    }

    animFrameRef.current = requestAnimationFrame(processFrame);
  }, [isCameraActive, showLandmarks]);

  useEffect(() => {
    if (isCameraActive) {
      animFrameRef.current = requestAnimationFrame(processFrame);
    } else {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
      const canvas = canvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        ctx?.clearRect(0, 0, canvas.width, canvas.height);
      }
    }
    return () => {
      if (animFrameRef.current) cancelAnimationFrame(animFrameRef.current);
    };
  }, [isCameraActive, processFrame]);

  // Handle detection events: update detection bar, accumulate Arabic text, trigger Gemini
  const handleIncomingPrediction = useCallback((data: Prediction) => {
    const uiState = liveUiStateRef.current;
    const rearmedLabels = data.diagnostics?.smoothing?.rearmed_labels ?? [];
    if (
      lastAddedSignRef.current.label
      && rearmedLabels.includes(lastAddedSignRef.current.sourceLabel)
    ) {
      lastAddedSignRef.current = {
        label: '',
        sourceLabel: '',
        sequenceSegmentId: -1,
        time: 0,
      };
    }
    if (data.status === 'DETECTED' && data.label && data.label !== 'No signs detected in video') {
      const predictionModelId = data.model_id;
      const manualSelection = data.extra?.manual_selection === true;
      if (predictionModelId) {
        setManualCandidateChoices((previous) => {
          const next = { ...previous };
          delete next[predictionModelId];
          return next;
        });
      }
      if (manualSelection) {
        setManualSelectionPendingModel(null);
        setManualCandidateError(null);
      }
      const conf = data.confidence ?? 0;
      const arabicLabel = typeof data.extra?.arabic_label === 'string'
        ? data.extra.arabic_label
        : null;
      const resultLabel = data.model_id === 'karsl502' && arabicLabel ? arabicLabel : data.label;
      setLatestDetection({
        label: resultLabel,
        confidence: conf,
        model_id: data.model_id ?? '',
        timestamp: Date.now(),
        status: 'VERIFIED',
      });

      // Trigger Gemini evaluation when top_candidates are available
      if (uiState.geminiEnabled && data.top_candidates && data.top_candidates.length > 0) {
        triggerGeminiEvaluation(data.top_candidates, data.label, data.model_id ?? '');
      }

      // Character / Word accumulator debouncer
      const confidenceConfirmation = uiState.predictionConfirmationMode === 'confidence_threshold';
      if (
        data.diagnostics
        && uiState.isAccumulatorActive
        && confidenceConfirmation
        && conf < uiState.confidenceThreshold
      ) {
        setAccumulatorThresholdRejections((count) => count + 1);
      }
      if (
        manualSelection
        || (
          uiState.isAccumulatorActive
          && (!confidenceConfirmation || conf >= uiState.confidenceThreshold)
        )
      ) {
        const now = Date.now();
        const last = lastAddedSignRef.current;
        const sequenceSegmentId = data.diagnostics?.sequence_segment_id ?? 0;
        if (
          manualSelection
          || last.label !== resultLabel
          || last.sequenceSegmentId !== sequenceSegmentId
          || (now - last.time > 1500)
        ) {
          lastAddedSignRef.current = {
            label: resultLabel,
            sourceLabel: data.label,
            sequenceSegmentId,
            time: now,
          };
          setAccumulatedText(prev => {
            const sep = prev.length > 0 && !prev.endsWith(' ') && resultLabel.length > 1 ? ' ' : '';
            return prev + sep + resultLabel;
          });
        }
      }
    } else if (data.status === 'NOT_DETECTED') {
      const liveStopGate = data.diagnostics?.raw_rejection_reason === 'no_hand_landmarks_in_current_frame'
        || data.diagnostics?.raw_rejection_reason === 'hand_landmark_extraction_failed'
        || data.diagnostics?.raw_rejection_reason === 'motion_gate'
        || data.diagnostics?.raw_rejection_reason === 'motion_inactivity_timeout';
      if (liveStopGate) {
        setManualCandidateChoices({});
        setManualSelectionPendingModel(null);
        setLatestDetection(null);
        setLatestGeminiEvaluation(null);
        return;
      }
      const extra = data.extra ?? {};
      if (extra.confirmation_mode === 'manual_top5_intersection') {
        setManualCandidateError(null);
        const choices = Array.isArray(extra.candidate_choices)
          ? extra.candidate_choices
            .filter((choice): choice is CandidateItem => (
              typeof choice === 'object'
              && choice !== null
              && 'label' in choice
              && typeof choice.label === 'string'
            ))
            .map((choice) => ({
              ...choice,
              confidence: typeof choice.confidence === 'number' ? choice.confidence : 0,
            }))
          : [];
        if (data.diagnostics?.motion_gate?.state === 'CLOSED') {
          setManualCandidateChoices({});
        } else if (choices.length > 0) {
          setManualCandidateChoices((previous) => ({
            ...previous,
            [data.model_id ?? 'unknown']: choices,
          }));
        }
      } else {
        setManualCandidateChoices({});
      }
      if (extra.evaluation_state === 'pending' && typeof extra.top_candidate === 'string') {
        const candidate = data.top_candidates?.find(
          (item) => item.label === extra.top_candidate
        ) ?? data.top_candidates?.[0];
        const rawConfidence = typeof extra.raw_confidence === 'number'
          ? extra.raw_confidence
          : candidate?.confidence ?? 0;
        setLatestDetection({
          label: data.model_id === 'karsl502' && typeof candidate?.arabic_label === 'string'
            ? candidate.arabic_label
            : extra.top_candidate,
          confidence: rawConfidence,
          model_id: data.model_id ?? '',
          timestamp: Date.now(),
          status: 'EVALUATING',
          votes: typeof extra.votes === 'number' ? extra.votes : 0,
          required_votes: typeof extra.required_votes === 'number' ? extra.required_votes : 0,
        });
        return;
      }
      setLatestDetection(prev => {
        if (!prev) return null;
        // Fade to SCANNING if no detection for 1s
        if (Date.now() - prev.timestamp > 1000) {
          return { ...prev, status: 'SCANNING' };
        }
        return prev;
      });
    } else if (data.status === 'ERROR' && data.model_id) {
      const predictionModelId = data.model_id;
      if (data.extra?.manual_selection === true) {
        setManualSelectionPendingModel(null);
      }
      setManualCandidateChoices((previous) => {
        const next = { ...previous };
        delete next[predictionModelId];
        return next;
      });
    }
  }, [triggerGeminiEvaluation]);

  // Build WebSocket URL with active model filter and window parameters
  const buildWsUrl = useCallback((sid: string) => {
    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const params = new URLSearchParams();
    if (activeModelIds.size > 0) {
      params.set('models', Array.from(activeModelIds).join(','));
    }
    params.set('overlay', String(inferenceOverlay));
    params.set('jump', String(jumpOnDetection));
    params.set('ignore_after_detection_frames', String(ignoreAfterDetectionFrames));
    params.set('displacement', String(displacement));
    params.set('window_seconds', String(windowSeconds));
    params.set('fps', String(fps));
    params.set('window_model_id', windowModelId);
    params.set('overlay_model_id', inferenceOverlay ? windowModelId : '');
    params.set('prediction_confirmation_mode', predictionConfirmationMode);
    params.set('confirmation_windows', String(confirmationWindows));
    params.set('prediction_confidence_threshold', String(confidenceThreshold));
    params.set('landmark_smoothing_alpha', String(landmarkSmoothingAlpha));
    params.set('landmark_smoothing_enabled', String(landmarkSmoothingEnabled));
    params.set('sliding_stabilization_enabled', String(slidingStabilizationEnabled));
    params.set('landmark_smoothing_method', landmarkSmoothingMethod);
    params.set('landmark_min_cutoff', String(landmarkMinCutoff));
    params.set('landmark_beta', String(landmarkBeta));
    params.set('landmark_derivative_cutoff', String(landmarkDerivativeCutoff));
    params.set('hand_visibility_enabled', String(handVisibilityEnabled));
    params.set('landmark_smoothing_model_id', windowModelId);
    params.set('sequence_controller_enabled', String(sequenceControllerEnabled));
    params.set('static_pose_recognition', String(staticPoseRecognition));
    params.set('suppress_duplicate_predictions', String(duplicatePredictionSuppression));
    params.set('sequence_start_threshold', String(motionThreshold));
    params.set('sequence_stop_threshold', String(motionStopThreshold));
    params.set('sequence_inactivity_seconds', String(motionInactivitySeconds));
    params.set('sequence_start_frames', String(motionStartFrames));
    params.set('segmentation_mode', segmentationModeRef.current);
    params.set('gesture_confirmation_frames', String(gestureSettingsRef.current.confirmation_frames));
    params.set('gesture_debounce_seconds', String(gestureSettingsRef.current.debounce_seconds));
    params.set('gesture_max_recording_seconds', String(gestureSettingsRef.current.max_recording_seconds));
    params.set('gesture_thumb_extension_ratio', String(gestureSettingsRef.current.thumb_extension_ratio));
    params.set('gesture_finger_extension_ratio', String(gestureSettingsRef.current.finger_extension_ratio));
    params.set('gesture_folded_finger_max_angle', String(gestureSettingsRef.current.folded_finger_max_angle));
    params.set('gesture_extended_finger_min_angle', String(gestureSettingsRef.current.extended_finger_min_angle));
    params.set('gesture_thumb_joint_min_angle', String(gestureSettingsRef.current.thumb_joint_min_angle));
    params.set('landmark_diagnostics_enabled', String(showLandmarks));
    const cameraSettings = streamRef.current?.getVideoTracks()[0]?.getSettings();
    if (cameraSettings?.frameRate) params.set('camera_fps', String(cameraSettings.frameRate));
    if (cameraSettings?.width) params.set('camera_width', String(cameraSettings.width));
    if (cameraSettings?.height) params.set('camera_height', String(cameraSettings.height));
    return `${protocol}//${window.location.host}/api/recognition/ws/${sid}?${params.toString()}`;
  }, [
    activeModelIds,
    inferenceOverlay,
    jumpOnDetection,
    ignoreAfterDetectionFrames,
    displacement,
    windowSeconds,
    fps,
    windowModelId,
    landmarkSmoothingEnabled,
    slidingStabilizationEnabled,
    landmarkSmoothingMethod,
    landmarkMinCutoff,
    landmarkBeta,
    landmarkDerivativeCutoff,
    handVisibilityEnabled,
    sequenceControllerEnabled,
    staticPoseRecognition,
    duplicatePredictionSuppression,
    motionThreshold,
    motionStopThreshold,
    motionInactivitySeconds,
    motionStartFrames,
    showLandmarks,
    predictionConfirmationMode,
    confirmationWindows,
    confidenceThreshold,
    landmarkSmoothingAlpha,
  ]);

  // Frame streaming to backend WebSocket
  useEffect(() => {
    if (!isCameraActive || !sessionId) return;

    const wsUrl = buildWsUrl(sessionId);
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;
    let sessionResetComplete = false;
    const initialSegmentationMode = segmentationModeRef.current;

    ws.onopen = () => {
      ws.send(JSON.stringify({ type: 'reset' }));
      if (segmentationModeRef.current !== initialSegmentationMode) {
        ws.send(JSON.stringify({
          type: 'set_segmentation_mode',
          mode: segmentationModeRef.current,
        }));
      }
    };

    ws.onclose = () => {
      setManualSelectionPendingModel(null);
      if (segmentationModeRef.current === 'gesture') {
        setGestureSegmentationStatus((previous) =>
          previous?.state === 'RECORDING'
            ? {
                ...previous,
                state: 'IDLE',
                event: 'cancelled',
                reason: 'websocket_disconnected',
                recorded_frames: 0,
              }
            : previous,
        );
      }
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.manual_selection_error) {
          setManualSelectionPendingModel(null);
          setManualCandidateError(data.error_message ?? 'Manual candidate selection failed.');
        } else if (data.status === 'SEQUENCE_DIAGNOSTICS') {
          setSequenceDiagnostics(data.motion_gate ?? null);
          setTrackingDiagnostics(data.tracking ?? null);
          setGestureSegmentationStatus((previous) => ({
            ...previous,
            ...(data.gesture_segmentation ?? {}),
            event: data.gesture_segmentation?.event ?? previous?.event,
            reason: data.gesture_segmentation?.event
              ? data.gesture_segmentation.reason
              : previous?.event
                ? previous.reason
                : data.gesture_segmentation?.reason,
          }));
          if (data.motion_gate?.state === 'CLOSED') {
            setManualCandidateChoices({});
            setManualSelectionPendingModel(null);
          }
        } else if (data.status === 'SEGMENTATION_STATUS') {
          setGestureSegmentationStatus((previous) => ({
            ...previous,
            ...data,
          }));
          if (data.error_message) setGestureConfigError(data.error_message);
          else if (data.event === 'completed' || data.event === 'ready') {
            setGestureConfigError(null);
          }
        } else if (data.status === 'GESTURE_CONFIG_UPDATED') {
          setGestureConfigError(null);
        } else if (data.status === 'LANDMARK_DIAGNOSTICS') {
          backendLandmarksRef.current = data.landmarks ?? null;
        } else if (data.status === 'NO_MODEL') {
          setNoModelMessage('No model yet trained.');
        } else if (data.status === 'SESSION_RESET') {
          sessionResetComplete = true;
          lastAddedSignRef.current = {
            label: '',
            sourceLabel: '',
            sequenceSegmentId: -1,
            time: 0,
          };
        } else if (data.status === 'CONFIG_UPDATED') {
          setWindowConfigError(null);
        } else if (data.status === 'ERROR' && !data.model_id) {
          if (segmentationModeRef.current === 'gesture') {
            setGestureConfigError(data.error_message ?? 'Gesture configuration failed.');
          } else {
            setWindowConfigError(data.error_message ?? 'Window config update failed.');
          }
        } else if (data.status) {
          if (
            data.status === 'ERROR' &&
            typeof data.error_message === 'string' &&
            data.error_message.startsWith('Model not loaded:')
          ) {
            const errorKey = `${data.model_id ?? ''}\u0000${data.error_message}`;
            if (unavailableModelErrorsRef.current.has(errorKey)) return;
            unavailableModelErrorsRef.current.add(errorKey);
          }
          setPredictions(prev => [data, ...prev.slice(0, 19)]);
          if (data.interpreted_sequence?.text !== undefined) {
            setBackendSequenceText(data.interpreted_sequence.text);
          }
          handleIncomingPrediction(data);
        }
      } catch (err) {
        console.error('WebSocket parse error:', err);
      }
    };

    const intervalMs = Math.max(33, Math.round(1000 / fps));
    const intervalId = setInterval(() => {
      if (
        sessionResetComplete &&
        ws.readyState === WebSocket.OPEN &&
        ws.bufferedAmount < 512 * 1024 &&
        videoRef.current &&
        videoRef.current.readyState >= 2
      ) {
        if (!offscreenCanvasRef.current) {
          offscreenCanvasRef.current = document.createElement('canvas');
        }
        const osc = offscreenCanvasRef.current;
        const video = videoRef.current;
        if (!video.videoWidth || !video.videoHeight) return;
        const scale = Math.min(1, 640 / Math.max(video.videoWidth, video.videoHeight));
        const frameWidth = Math.max(1, Math.round(video.videoWidth * scale));
        const frameHeight = Math.max(1, Math.round(video.videoHeight * scale));
        osc.width = frameWidth;
        osc.height = frameHeight;
        const octx = osc.getContext('2d');
        if (octx) {
          octx.drawImage(video, 0, 0, frameWidth, frameHeight);
          const base64Data = osc.toDataURL('image/jpeg', 0.80);
          ws.send(JSON.stringify({
            type: 'frame',
            image: base64Data,
            video_time_s: video.currentTime,
          }));
        }
      }
    }, intervalMs);

    return () => {
      clearInterval(intervalId);
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
    };
  }, [isCameraActive, sessionId, buildWsUrl, fps, handleIncomingPrediction]);

  // Keyboard shortcut listener: Space -> ' ' and Backspace -> delete last char
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable)) {
        return;
      }
      if (e.code === 'Space') {
        e.preventDefault();
        setAccumulatedText(prev => prev + ' ');
      } else if (e.code === 'Backspace') {
        e.preventDefault();
        setAccumulatedText(prev => prev.slice(0, -1));
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  // Text-to-Speech (TTS) for Arabic sentence — delegates to independent TTSService
  const handleSpeakArabic = () => {
    if (!accumulatedText) return;
    ttsService.speak(accumulatedText);
  };

  // Copy text to clipboard
  const handleCopyText = async () => {
    if (!accumulatedText) return;
    try {
      await navigator.clipboard.writeText(accumulatedText);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard fallback
    }
  };

  // Camera start / stop handlers
  const startCamera = async () => {
    setCameraError(null);
    setAccumulatorThresholdRejections(0);
    backendLandmarksRef.current = null;
    setSequenceDiagnostics(null);
    setTrackingDiagnostics(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play();
      }
      setIsCameraActive(true);
    } catch (err: any) {
      console.error('Camera access error:', err);
      setCameraError(err.message || 'Camera access denied or device not found.');
      setIsCameraActive(false);
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
    backendLandmarksRef.current = null;
    setIsCameraActive(false);
  };

  // Video Upload Handlers
  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    setUploadError(null);
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith('video/')) {
      setUploadError('Please select a valid video file (MP4, WebM, AVI, MOV).');
      return;
    }

    setVideoFile(file);
    if (videoPreviewUrl) URL.revokeObjectURL(videoPreviewUrl);
    setVideoPreviewUrl(URL.createObjectURL(file));
  };

  const handleProcessVideo = async () => {
    if (!videoFile) return;
    setIsUploading(true);
    setUploadError(null);

    const formData = new FormData();
    formData.append('file', videoFile);
    formData.append('overlay', String(inferenceOverlay));
    formData.append('overlay_model_id', inferenceOverlay ? windowModelId : '');
    formData.append('sampling_fps', String(fps));
    formData.append('landmark_smoothing_enabled', String(landmarkSmoothingEnabled));
    formData.append('sliding_stabilization_enabled', String(slidingStabilizationEnabled));
    formData.append('landmark_smoothing_method', landmarkSmoothingMethod);
    formData.append('landmark_smoothing_model_id', windowModelId);
    formData.append('landmark_smoothing_alpha', String(landmarkSmoothingAlpha));
    formData.append('landmark_min_cutoff', String(landmarkMinCutoff));
    formData.append('landmark_beta', String(landmarkBeta));
    formData.append('landmark_derivative_cutoff', String(landmarkDerivativeCutoff));
    formData.append('hand_visibility_enabled', String(handVisibilityEnabled));
    formData.append('movement_detection_enabled', String(sequenceControllerEnabled));
    formData.append('sequence_start_threshold', String(motionThreshold));
    formData.append('sequence_stop_threshold', String(motionStopThreshold));
    formData.append('sequence_inactivity_seconds', String(motionInactivitySeconds));
    formData.append('sequence_start_frames', String(motionStartFrames));
    formData.append('static_pose_recognition', String(staticPoseRecognition));
    formData.append(
      'sliding_window_overrides',
      JSON.stringify(
        Object.fromEntries(
          models
            .filter((model) => model.supports_sliding_window)
            .map((model) => [
              model.id,
              slidingWindowByModel[model.id] ?? (model.sliding_window_enabled !== false),
            ])
        )
      )
    );
    if (sessionId) formData.append('session_id', sessionId);

    try {
      const res = await fetch('/api/recognition/predict-video', {
        method: 'POST',
        body: formData,
      });

      if (res.status === 400) {
        const errorData = await res.json();
        if (errorData.detail === 'No model yet trained.') {
          setNoModelMessage('No model yet trained.');
        } else {
          setUploadError(errorData.detail || 'Video processing failed.');
        }
        return;
      }

      if (!res.ok) {
        const errorData = await res.json();
        throw new Error(errorData.detail || 'Server error during processing.');
      }

      const data = await res.json();
      if (data.interpreted_sequence?.text !== undefined) {
        setBackendSequenceText(data.interpreted_sequence.text);
      }
      const videoPredictions = Array.isArray(data.window_predictions)
        ? data.window_predictions
        : data.predictions;
      if (videoPredictions && videoPredictions.length > 0) {
        setPredictions(videoPredictions);
        for (const p of videoPredictions) {
          handleIncomingPrediction(p);
        }
      } else {
        setPredictions([{
          status: 'NOT_DETECTED',
          timestamp: Date.now() / 1000,
          label: 'No signs detected in video',
        }]);
      }
    } catch (err: any) {
      setUploadError(err.message || 'Failed to upload and process video.');
    } finally {
      setIsUploading(false);
    }
  };

  // Human readable active model description
  const activeCount = activeModelIds.size === 0 ? models.length : activeModelIds.size;
  const isAllActive = activeModelIds.size === 0 || activeModelIds.size === models.length;
  const filteredCatalogModels = models.filter((model) => {
    const idMatch = !catalogIdFilter
      || model.id.toLowerCase().includes(catalogIdFilter.toLowerCase())
      || (model.name || '').toLowerCase().includes(catalogIdFilter.toLowerCase());
    const inputMatch = catalogInputFilter === 'all'
      || (catalogInputFilter === 'video' && model.input_type === 'video_window')
      || (catalogInputFilter === 'landmark' && model.input_type === 'landmark_window')
      || (catalogInputFilter === 'frame' && model.input_type === 'individual_frame');
    const dataMatch = catalogDataFilter === 'all' || model.data_type === catalogDataFilter;
    const deviceMatch = catalogDeviceFilter === 'all' || model.device === catalogDeviceFilter;
    const taskMatch = catalogTaskFilter === 'all' || model.recognition_task === catalogTaskFilter;
    const statusMatch = catalogStatusFilter === 'all'
      || model.runtime_status === catalogStatusFilter
      || (catalogStatusFilter === 'loaded' && model.loaded);
    return idMatch && inputMatch && dataMatch && deviceMatch && taskMatch && statusMatch;
  });

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <div className="header-brand">
          <Cpu className="brand-icon" />
          <div>
            <h1>ESL Processing & Inference Platform</h1>
            <p className="subtitle">Holistic Arabic Sign Language Real-Time Translation & Video Inference</p>
          </div>
        </div>

        {/* Top-Level Page Navigation */}
        <nav className="primary-nav">
          <button
            className={`primary-nav-btn ${currentPage === 'recognition' ? 'active' : ''}`}
            onClick={() => setCurrentPage('recognition')}
          >
            <Activity size={18} />
            <span>Recognition</span>
          </button>
          <button
            className={`primary-nav-btn ${currentPage === 'learning' ? 'active' : ''}`}
            onClick={() => setCurrentPage('learning')}
          >
            <Sparkles size={18} />
            <span>Video Learning</span>
          </button>
          <button
            className={`primary-nav-btn ${currentPage === 'evaluation' ? 'active' : ''}`}
            onClick={() => setCurrentPage('evaluation')}
          >
            <BarChart3 size={18} />
            <span>Evaluation</span>
          </button>
          <button
            className={`primary-nav-btn ${currentPage === 'karsl' ? 'active' : ''}`}
            onClick={() => {
              stopCamera();
              setCurrentPage('karsl');
            }}
          >
            <Languages size={18} />
            <span>Sign Tools</span>
          </button>
        </nav>

        <div className="header-status">
          <span className={`status-pill ${modelCount > 0 ? 'active' : 'idle'}`}>
            {modelCount > 0 ? `${modelCount} Model(s) Loaded` : 'No Model Loaded'}
          </span>
          <button className="btn-icon" onClick={checkModels} title="Refresh Models">
            <RefreshCw size={16} />
          </button>
        </div>
      </header>

      {/* Page 1: Recognition Platform (Live Camera & Video Upload) */}
      {currentPage === 'recognition' && (
        <main className="main-content">
          {/* Left Column: Media Input, Live Detection Bar & Sentence Accumulator */}
          <section className="media-section">
            {/* Tabs for Input Modes */}
            <div className="tab-bar">
              <button
                className={`tab-btn ${mediaMode === 'camera' ? 'active' : ''}`}
                onClick={() => setMediaMode('camera')}
              >
                <Camera size={18} />
                <span>Live Camera Stream</span>
              </button>
              <button
                className={`tab-btn ${mediaMode === 'video' ? 'active' : ''}`}
                onClick={() => setMediaMode('video')}
              >
                <Video size={18} />
                <span>Video File Upload</span>
              </button>
            </div>

            {/* Mode 1: Camera Input */}
            {mediaMode === 'camera' && (
            <div className="camera-card">
              <div className="viewport-wrapper">
                <video
                  ref={videoRef}
                  className="video-element"
                  autoPlay
                  playsInline
                  muted
                />
                <canvas ref={canvasRef} className="overlay-canvas" />

                {!isCameraActive && (
                  <div className="viewport-placeholder">
                    <Camera size={48} className="placeholder-icon" />
                    <p>Camera is currently stopped</p>
                    <button className="btn btn-primary" onClick={startCamera}>
                      <Play size={16} /> Start Camera
                    </button>
                  </div>
                )}
              </div>

              {cameraError && (
                <div className="alert alert-error">
                  <AlertCircle size={18} />
                  <span>{cameraError}</span>
                </div>
              )}

              {/* Camera Controls */}
              <div className="control-bar">
                {isCameraActive ? (
                  <button className="btn btn-danger" onClick={stopCamera}>
                    <Square size={16} /> Stop Camera
                  </button>
                ) : (
                  <button className="btn btn-primary" onClick={startCamera}>
                    <Play size={16} /> Start Camera
                  </button>
                )}

                <button
                  className={`btn ${showLandmarks ? 'btn-toggle-on' : 'btn-toggle-off'}`}
                  onClick={() => setShowLandmarks(!showLandmarks)}
                  title="Show or hide the landmarks returned by the backend inference tracker."
                >
                  {showLandmarks ? <Eye size={16} /> : <EyeOff size={16} />}
                  <span>Preview Skeleton {showLandmarks ? 'ON' : 'OFF'}</span>
                </button>

                <button
                  className={`btn ${inferenceOverlay ? 'btn-toggle-on' : 'btn-toggle-off'}`}
                  onClick={() => setInferenceOverlay(!inferenceOverlay)}
                  disabled={!supportsInputOverlay}
                  title={supportsInputOverlay
                    ? 'Experimentally overlay MediaPipe landmarks for this RGB model.'
                    : 'This model does not accept a rendered landmark overlay.'}
                >
                  <Layers size={16} />
                  <span>Overlay input for {windowModelId}: {supportsInputOverlay ? (inferenceOverlay ? 'ON' : 'OFF') : 'NOT USED'}</span>
                </button>

                {showLandmarks && (
                  <span className="holistic-badge" title="Full body tracking active: Head, Torso, Arms, Legs & Knuckles">
                    <Layers size={13} />
                    Backend Landmark Tracking Active
                  </span>
                )}
              </div>
            </div>
          )}

          {/* Mode 2: Video File Upload */}
          {mediaMode === 'video' && (
            <div className="upload-card">
              <div className="upload-dropzone">
                <input
                  type="file"
                  id="video-input"
                  accept="video/mp4,video/webm,video/avi,video/quicktime"
                  onChange={handleFileChange}
                  className="file-input"
                />
                <label htmlFor="video-input" className="file-label">
                  <Upload size={36} />
                  <span>{videoFile ? videoFile.name : 'Choose or drag a video file (MP4, WebM, AVI)'}</span>
                  <small>Max file size: 500 MB</small>
                </label>
              </div>

              {videoPreviewUrl && (
                <div className="video-preview-wrapper">
                  <video src={videoPreviewUrl} controls className="uploaded-video-player" />
                </div>
              )}

              {uploadError && (
                <div className="alert alert-error">
                  <AlertCircle size={18} />
                  <span>{uploadError}</span>
                </div>
              )}

              <div className="control-bar">
                <button
                  className="btn btn-primary"
                  onClick={handleProcessVideo}
                  disabled={!videoFile || isUploading}
                >
                  {isUploading ? <RefreshCw className="spin" size={16} /> : <Play size={16} />}
                  <span>{isUploading ? 'Processing Video...' : 'Run Recognition'}</span>
                </button>

                <button
                  className={`btn ${inferenceOverlay ? 'btn-toggle-on' : 'btn-toggle-off'}`}
                  onClick={() => setInferenceOverlay(!inferenceOverlay)}
                  disabled={!supportsInputOverlay}
                  title={supportsInputOverlay
                    ? 'Experimentally overlay MediaPipe landmarks for this RGB model.'
                    : 'This model does not accept a rendered landmark overlay.'}
                >
                  <Layers size={16} />
                  <span>Overlay input for {windowModelId}: {supportsInputOverlay ? (inferenceOverlay ? 'ON' : 'OFF') : 'NOT USED'}</span>
                </button>
              </div>
            </div>
          )}

          {/* === 1. LIVE DETECTION BAR === */}
              <div className="detection-bar-container">
                <div className="detection-bar-header">
                  <div className="bar-title">
                    <Activity size={18} className="detection-icon" />
                    <span>شريط الاكتشاف المباشر (Live Detection Bar)</span>
                  </div>
                  <div className="stride-indicator">
                    <FastForward size={14} />
                    <span>
                      {jumpOnDetection ? 'Jump on Detection: ON' : `Displacement: ${displacement} frames`}
                    </span>
                  </div>
                </div>

                <div className="detection-bar-body">
                  <div className="detected-sign-box">
                    {latestDetection ? (
                      <span
                        className={`sign-char-badge animate-pop${latestDetection.status === 'EVALUATING' ? ' candidate-pending' : ''}`}
                        dir="rtl"
                      >
                        {latestDetection.label}
                      </span>
                    ) : (
                      <span className="sign-char-placeholder">—</span>
                    )}
                  </div>

                  <div className="detection-details">
                    <div className="detection-status-row">
                      <span className={`status-tag ${
                        latestDetection?.status === 'VERIFIED'
                          ? 'tag-verified'
                          : latestDetection?.status === 'EVALUATING'
                            ? 'tag-evaluating'
                            : 'tag-scanning'
                      }`}>
                        {latestDetection?.status === 'VERIFIED'
                          ? '✓ تم التحقق (VERIFIED)'
                          : latestDetection?.status === 'EVALUATING'
                            ? `◌ EVALUATING (${latestDetection.votes ?? 0}/${latestDetection.required_votes ?? 0})`
                            : '⟳ جاري المسح (SCANNING)'}
                      </span>
                      {latestDetection?.model_id && (
                        <span className="model-source-tag">الموديل: {latestDetection.model_id}</span>
                      )}
                    </div>

                    <div className="confidence-meter-container">
                      <div className="meter-label-row">
                        <span>نسبة الثقة (Confidence)</span>
                        <strong>{latestDetection ? (latestDetection.confidence * 100).toFixed(1) : 0}%</strong>
                      </div>
                      <div className="confidence-track">
                        <div
                          className="confidence-fill"
                          style={{
                            width: `${Math.min(100, Math.max(0, (latestDetection?.confidence ?? 0) * 100))}%`,
                            backgroundColor: latestDetection?.status === 'EVALUATING'
                              ? '#94a3b8'
                              : latestDetection?.status === 'VERIFIED'
                                ? '#10b981'
                                : '#f59e0b',
                          }}
                        />
                      </div>
                    </div>
                  </div>
                </div>
              </div>

              <section className="segmentation-mode-panel" aria-label="Segmentation mode">
                <div className="segmentation-mode-header">
                  <label className="diagnostic-toggle">
                    Gesture-controlled segmentation
                    <input
                      type="checkbox"
                      checked={gestureSegmentationEnabled}
                      onChange={(event) => changeSegmentationMode(event.target.checked)}
                    />
                  </label>
                  <strong>
                    Active mode: {gestureSegmentationEnabled ? 'Gesture-controlled' : 'Automatic'}
                  </strong>
                </div>
                <p aria-live="polite">
                  {!gestureSegmentationEnabled
                    ? 'Automatic segmentation is active.'
                    : gestureSegmentationStatus?.state === 'RECORDING'
                      ? gestureSegmentationStatus.tracking_failures
                        ? `Tracked hand temporarily missing (${gestureSegmentationStatus.tracking_failures}/${gestureSegmentationStatus.max_tracking_failures ?? 5}); recording ${gestureSegmentationStatus.elapsed_seconds?.toFixed(1) ?? '0.0'}s.`
                        : `Recording individual sign (${gestureSegmentationStatus.recorded_frames ?? 0} frames, ${gestureSegmentationStatus.elapsed_seconds?.toFixed(1) ?? '0.0'}/${gestureSettings.max_recording_seconds}s).`
                      : gestureSegmentationStatus?.state === 'PROCESSING'
                        ? 'Stop gesture detected. Processing recognition…'
                        : gestureSegmentationStatus?.event === 'start_detected'
                          ? 'Thumbs-up detected. Recording individual sign.'
                          : gestureSegmentationStatus?.event === 'stop_detected'
                            ? 'Open palm detected. Processing recognition…'
                            : gestureSegmentationStatus?.event === 'completed'
                            ? gestureSegmentationStatus.reason === 'no_model_window_ready'
                              ? 'Segment ended, but no model window was ready. Try a longer sign segment.'
                              : 'Recognition completed. Waiting for the next thumbs-up.'
                              : gestureSegmentationStatus?.event === 'cancelled'
                                ? `Recording cancelled: ${gestureSegmentationStatus.reason ?? 'cancelled'}.`
                                : gestureSegmentationStatus?.event === 'failed'
                                  ? `Recording failed: ${gestureConfigError ?? gestureSegmentationStatus.reason ?? 'recognition failed'}.`
                                  : gestureSegmentationStatus?.reason === 'confirming_thumbs_up'
                                    ? 'Thumbs-up detected; confirming gesture…'
                                    : gestureSegmentationStatus?.reason === 'confirming_open_palm'
                                      ? 'Open palm detected; confirming stop…'
                                      : 'Waiting for a confirmed thumbs-up gesture.'}
                </p>
                {gestureSegmentationEnabled && (
                  <>
                    <div className="gesture-settings-grid">
                      <label>
                        Gesture confirmation frames
                        <input
                          type="range"
                          min={1}
                          max={30}
                          value={gestureSettings.confirmation_frames}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'confirmation_frames',
                            Math.min(30, Math.max(1, Number(event.target.value) || 1)),
                          )}
                        />
                      </label>
                      <label>
                        Debounce (seconds)
                        <input
                          type="range"
                          min={0}
                          max={10}
                          step={0.1}
                          value={gestureSettings.debounce_seconds}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'debounce_seconds',
                            Math.min(10, Math.max(0, Number(event.target.value) || 0)),
                          )}
                        />
                      </label>
                      <label>
                        Maximum recording (seconds)
                        <input
                          type="number"
                          min={1}
                          max={30}
                          step={1}
                          value={gestureSettings.max_recording_seconds}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'max_recording_seconds',
                            Math.min(30, Math.max(1, Number(event.target.value) || 1)),
                          )}
                        />
                      </label>
                      <label>
                        Thumb extension ratio
                        <input
                          type="number"
                          min={0.1}
                          max={4}
                          step={0.05}
                          value={gestureSettings.thumb_extension_ratio}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'thumb_extension_ratio',
                            Math.min(4, Math.max(0.1, Number(event.target.value) || 0.1)),
                          )}
                        />
                      </label>
                      <label>
                        Finger extension ratio
                        <input
                          type="number"
                          min={0.1}
                          max={4}
                          step={0.05}
                          value={gestureSettings.finger_extension_ratio}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'finger_extension_ratio',
                            Math.min(4, Math.max(0.1, Number(event.target.value) || 0.1)),
                          )}
                        />
                      </label>
                      <label>
                        Folded finger max angle
                        <input
                          type="number"
                          min={30}
                          max={Math.min(170, gestureSettings.extended_finger_min_angle - 1)}
                          value={gestureSettings.folded_finger_max_angle}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'folded_finger_max_angle',
                            Math.min(
                              gestureSettings.extended_finger_min_angle - 1,
                              Math.max(30, Number(event.target.value) || 30),
                            ),
                          )}
                        />
                      </label>
                      <label>
                        Extended finger min angle
                        <input
                          type="number"
                          min={Math.max(90, gestureSettings.folded_finger_max_angle + 1)}
                          max={179}
                          value={gestureSettings.extended_finger_min_angle}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'extended_finger_min_angle',
                            Math.max(
                              gestureSettings.folded_finger_max_angle + 1,
                              Math.min(179, Number(event.target.value) || 90),
                            ),
                          )}
                        />
                      </label>
                      <label>
                        Thumb joint min angle
                        <input
                          type="number"
                          min={90}
                          max={179}
                          value={gestureSettings.thumb_joint_min_angle}
                          disabled={gestureSegmentationStatus?.state === 'RECORDING' || gestureSegmentationStatus?.state === 'PROCESSING'}
                          onChange={(event) => changeGestureSetting(
                            'thumb_joint_min_angle',
                            Math.min(179, Math.max(90, Number(event.target.value) || 90)),
                          )}
                        />
                      </label>
                    </div>
                    {gestureSegmentationStatus?.state === 'RECORDING' && (
                      <button
                        type="button"
                        className="gesture-cancel-button"
                        onClick={() => {
                          const socket = wsRef.current;
                          if (socket?.readyState === WebSocket.OPEN) {
                            socket.send(JSON.stringify({ type: 'cancel_gesture_recording' }));
                          }
                        }}
                      >
                        Cancel recording
                      </button>
                    )}
                  </>
                )}
                {gestureConfigError && <p className="gesture-config-error" role="alert">{gestureConfigError}</p>}
              </section>

              <details className="live-diagnostics">
                <summary>
                  Live settings & diagnostics · motion gate {sequenceControllerEnabled ? 'on' : 'off'}
                </summary>
                <div className="diagnostic-controls">
                  <details className="diagnostic-group">
                    <summary>Prediction confirmation</summary>
                    <div className="diagnostic-controls">
                  <label>
                    Prediction confirmation
                    <select
                      value={predictionConfirmationMode}
                      onChange={(event) => {
                        setManualCandidateChoices({});
                        setManualCandidateError(null);
                        setManualSelectionPendingModel(null);
                        setPredictionConfirmationMode(
                          event.target.value as
                            | 'top5_consensus'
                            | 'manual_top5_intersection'
                            | 'same_rank_consensus'
                            | 'rank_weighted_consensus'
                            | 'confidence_threshold'
                        );
                      }}
                    >
                      <option value="top5_consensus">Top prediction, then top-five hold</option>
                      <option value="manual_top5_intersection">Choose from shared top-five candidates</option>
                      <option value="same_rank_consensus">Same candidate, same rank</option>
                      <option value="rank_weighted_consensus">Rank-weighted top-five consistency</option>
                      <option value="confidence_threshold">Confidence threshold</option>
                    </select>
                  </label>
                  {predictionConfirmationMode === 'manual_top5_intersection' ? (
                    <small className="diagnostic-mode-help">
                      Candidates appearing in consecutive top-five lists stay provisional until you choose one.
                    </small>
                  ) : predictionConfirmationMode === 'confidence_threshold' ? (
                    <small className="diagnostic-mode-help">
                      This mode uses the Min Conf slider below as its prediction and text-accumulation threshold.
                    </small>
                  ) : (
                    <label title={
                      predictionConfirmationMode === 'same_rank_consensus'
                        ? 'A candidate must remain at the exact same rank in consecutive windows.'
                        : predictionConfirmationMode === 'rank_weighted_consensus'
                          ? 'Candidate ranks are scored across consecutive windows; confidence is not used.'
                          : "The current top prediction must stay in this model's top five for consecutive windows."
                    }>
                      {predictionConfirmationMode === 'same_rank_consensus'
                        ? 'Same-rank windows required'
                        : predictionConfirmationMode === 'rank_weighted_consensus'
                          ? 'Rank-weighted windows required'
                          : 'Top-five windows required'}
                      <input
                        type="number"
                        min={1}
                        max={30}
                        value={confirmationWindows}
                        onChange={(event) => setConfirmationWindows(
                          Math.min(30, Math.max(1, Number(event.target.value) || 1))
                        )}
                      />
                    </label>
                  )}
                  <label className="diagnostic-toggle">
                    Suppress duplicate predictions
                    <input
                      type="checkbox"
                      checked={duplicatePredictionSuppression}
                      onChange={(event) => setDuplicatePredictionSuppression(event.target.checked)}
                    />
                  </label>
                  <small className="diagnostic-mode-help">
                    Each model is evaluated independently. Rank-weighted mode sums rank points (rank 1 = 5 through rank 5 = 1), not confidence.
                  </small>
                    </div>
                  </details>
                  <details className="diagnostic-group">
                    <summary>Landmark input stabilization</summary>
                    <div className="diagnostic-controls">
                  <label className="diagnostic-toggle">
                    Stabilize selected landmark model input
                    <input
                      type="checkbox"
                      checked={landmarkSmoothingEnabled}
                      onChange={(event) => setLandmarkSmoothingEnabled(event.target.checked)}
                    />
                  </label>
                  <label className="diagnostic-toggle">
                    Sliding-window stabilization (about 2 seconds)
                    <input
                      type="checkbox"
                      checked={slidingStabilizationEnabled}
                      onChange={(event) => setSlidingStabilizationEnabled(event.target.checked)}
                    />
                  </label>
                  <label>
                    Selected-model input filter
                    <select
                      value={landmarkSmoothingMethod}
                      onChange={(event) => setLandmarkSmoothingMethod(event.target.value as 'ema' | 'one_euro')}
                    >
                      <option value="one_euro">One Euro (adaptive)</option>
                      <option value="ema">EMA</option>
                    </select>
                  </label>
                  {landmarkSmoothingMethod === 'ema' && (
                    <label>
                      Landmark EMA α
                      <input
                        type="number"
                        min={0.01}
                        max={1}
                        step={0.05}
                        value={landmarkSmoothingAlpha}
                        onChange={(event) => setLandmarkSmoothingAlpha(
                          Math.min(1, Math.max(0.01, Number(event.target.value) || 0.01))
                        )}
                      />
                    </label>
                  )}
                  <label>
                    One Euro min cutoff (motion score)
                    <input
                      type="number"
                      min={0.1}
                      max={10}
                      step={0.1}
                      value={landmarkMinCutoff}
                      onChange={(event) => setLandmarkMinCutoff(Math.min(10, Math.max(0.1, Number(event.target.value) || 0.1)))}
                    />
                  </label>
                  <label>
                    One Euro beta (motion score)
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.001}
                      value={landmarkBeta}
                      onChange={(event) => setLandmarkBeta(Math.min(1, Math.max(0, Number(event.target.value) || 0)))}
                    />
                  </label>
                  <label>
                    One Euro derivative cutoff
                    <input
                      type="number"
                      min={0.1}
                      max={10}
                      step={0.1}
                      value={landmarkDerivativeCutoff}
                      onChange={(event) => setLandmarkDerivativeCutoff(
                        Math.min(10, Math.max(0.1, Number(event.target.value) || 0.1))
                      )}
                    />
                  </label>
                    </div>
                  </details>
                  <details className="diagnostic-group" open>
                    <summary>
                      Motion gate · {sequenceControllerEnabled ? 'enabled' : 'disabled'}
                    </summary>
                    <small className="diagnostic-mode-help">
                      The gate uses tracked hand movement for both camera and uploaded video, including RGB-only models.
                      The threshold is normalized to 15 FPS; frames without tracked hands cannot start a sequence.
                    </small>
                    <div className="diagnostic-controls">
                  <label className="diagnostic-toggle">
                    Hand visibility filtering
                    <input
                      type="checkbox"
                      checked={handVisibilityEnabled}
                      onChange={(event) => setHandVisibilityEnabled(event.target.checked)}
                    />
                  </label>
                  <label className="diagnostic-toggle">
                    Motion-gated sequence controller
                    <input
                      type="checkbox"
                      checked={sequenceControllerEnabled}
                      disabled={gestureSegmentationEnabled}
                      onChange={(event) => setSequenceControllerEnabled(event.target.checked)}
                    />
                  </label>
                  <label>
                    Motion start threshold (normalized to 15 FPS)
                    <input
                      type="number"
                      min={0.0001}
                      max={0.2}
                      step={0.0001}
                      value={motionThreshold}
                      disabled={gestureSegmentationEnabled}
                      onChange={(event) => {
                        const nextThreshold = Math.min(0.2, Math.max(0.0001, Number(event.target.value) || 0.0001));
                        setMotionThreshold(nextThreshold);
                        setMotionStopThreshold((threshold) => Math.min(threshold, Math.max(0, nextThreshold - 0.0001)));
                      }}
                    />
                  </label>
                  <label>
                    Motion stop threshold (normalized to 15 FPS)
                    <input
                      type="number"
                      min={0}
                      max={Math.max(0, motionThreshold - 0.0001)}
                      step={0.0001}
                      value={motionStopThreshold}
                      disabled={gestureSegmentationEnabled}
                      onChange={(event) => setMotionStopThreshold(
                        Math.min(Math.max(0, motionThreshold - 0.0001), Math.max(0, Number(event.target.value) || 0))
                      )}
                    />
                  </label>
                  <label>
                    Inactivity timeout (s)
                    <input
                      type="number"
                      min={0.1}
                      max={30}
                      step={0.1}
                      value={motionInactivitySeconds}
                      disabled={gestureSegmentationEnabled}
                      onChange={(event) => setMotionInactivitySeconds(Math.min(30, Math.max(0.1, Number(event.target.value) || 0.1)))}
                    />
                  </label>
                  <label>
                    Motion start frames
                    <input
                      type="number"
                      min={1}
                      max={30}
                      value={motionStartFrames}
                      disabled={gestureSegmentationEnabled}
                      onChange={(event) => setMotionStartFrames(Math.min(30, Math.max(1, Number(event.target.value) || 1)))}
                    />
                  </label>
                  <label className="diagnostic-toggle">
                    Allow configured static-pose models
                    <input
                      type="checkbox"
                      checked={staticPoseRecognition}
                      disabled={gestureSegmentationEnabled}
                      onChange={(event) => setStaticPoseRecognition(event.target.checked)}
                    />
                  </label>
                    </div>
                  </details>
                </div>
                <div className="diagnostic-grid">
                  <span>Sequence state: {sequenceDiagnostics?.state ?? 'waiting for camera'}</span>
                  <span>
                    Movement score: {sequenceDiagnostics?.movement_score?.toFixed(5) ?? '—'}
                    {' · '}start {sequenceDiagnostics?.start_threshold?.toFixed(5) ?? motionThreshold.toFixed(5)}
                    {' · '}stop {sequenceDiagnostics?.stop_threshold?.toFixed(5) ?? motionStopThreshold.toFixed(5)}
                    {' · '}ref {sequenceDiagnostics?.reference_fps ?? 15} FPS
                  </span>
                  <span>
                    Inactive: {sequenceDiagnostics?.inactive_for_seconds?.toFixed(3) ?? '—'}s
                    {' · '}collected frames: {sequenceDiagnostics?.collected_frames ?? 0}
                  </span>
                  <span>
                    Inference: {sequenceDiagnostics?.inference_status ?? 'waiting'}
                    {' · '}{sequenceDiagnostics?.reason ?? '—'}
                  </span>
                  <span>
                    Motion stabilization: {sequenceDiagnostics?.stabilization?.method ?? 'One Euro'}
                    {' · '}cutoff {sequenceDiagnostics?.stabilization?.min_cutoff?.toFixed(2) ?? landmarkMinCutoff.toFixed(2)}
                    {' · '}beta {sequenceDiagnostics?.stabilization?.beta?.toFixed(3) ?? landmarkBeta.toFixed(3)}
                    {' · '}derivative cutoff {sequenceDiagnostics?.stabilization?.derivative_cutoff?.toFixed(2) ?? landmarkDerivativeCutoff.toFixed(2)}
                    {' · '}outliers {sequenceDiagnostics?.stabilization?.outlier_count ?? 0}
                  </span>
                  <span>
                    Tracker: {String(trackingDiagnostics?.running_mode ?? '—')}
                    {' · '}{String(trackingDiagnostics?.backend ?? 'initializing')}
                    {' · '}timestamp adjusted: {trackingDiagnostics?.timestamp_adjusted ? 'yes' : 'no'}
                  </span>
                </div>
                {latestDiagnostics ? (
                  <>
                    <div className="diagnostic-grid">
                      <span>Model: {latestDiagnostics.model_id}</span>
                      <span>
                        Raw: {latestDiagnostics.raw_prediction?.label ?? latestDiagnostics.raw_prediction?.status ?? '—'}
                        {latestDiagnostics.raw_prediction?.confidence != null
                          ? ` (${(latestDiagnostics.raw_prediction.confidence * 100).toFixed(1)}%)`
                          : ''}
                      </span>
                      <span>
                        Smoothed: {latestDiagnostics.smoothed_prediction?.label ?? latestDiagnostics.smoothed_prediction?.status ?? '—'}
                      </span>
                      <span>
                        Suppressed: {latestDiagnostics.smoothing?.suppressed ? 'yes' : 'no'}
                        {' · '}
                        {latestDiagnostics.smoothing?.reason ?? 'unknown'}
                      </span>
                      {latestDiagnostics.raw_rejection_reason && (
                        <span>Raw rejection: {latestDiagnostics.raw_rejection_reason}</span>
                      )}
                      <span>
                        Window: {latestDiagnostics.source_frame_count ?? '—'} frames
                        {' · '}
                        {latestDiagnostics.window_duration_seconds != null
                          ? `${latestDiagnostics.window_duration_seconds.toFixed(3)}s`
                          : 'duration unavailable'}
                      </span>
                      <span>
                        Input: {latestDiagnostics.model_input_frame_count ?? '—'} temporal items
                        {' · '}
                        {JSON.stringify(latestDiagnostics.model_input_dimensions ?? {})}
                      </span>
                      <span>
                        FPS — camera: {latestDiagnostics.camera?.camera_track_fps?.toFixed(1) ?? '—'},
                        {' '}requested send: {latestDiagnostics.camera?.requested_send_fps?.toFixed(1) ?? '—'},
                        {' '}client media: {latestDiagnostics.camera?.observed_client_media_fps?.toFixed(1) ?? '—'},
                        {' '}server received: {latestDiagnostics.camera?.observed_server_receive_fps?.toFixed(1) ?? '—'}
                      </span>
                      <span>
                        Aspect ratio preserved: {latestDiagnostics.camera?.aspect_ratio_preserved == null
                          ? 'unknown'
                          : latestDiagnostics.camera.aspect_ratio_preserved ? 'yes' : 'no'}
                      </span>
                      <span>
                        MediaPipe result: {latestDiagnostics.landmarks?.extraction_result_frames ?? 0}/
                        {latestDiagnostics.landmarks?.observations ?? 0} frames;
                        {' '}{latestDiagnostics.landmarks?.detected_frames ?? 0} with landmarks;
                        {' '}{latestDiagnostics.landmarks?.frames_with_hands ?? 0} with hands
                        {' · '}{latestDiagnostics.landmarks?.frames_with_pose ?? 0} with pose;
                        {' '}{latestDiagnostics.landmarks?.frames_with_face ?? 0} with face
                        {' · '}{latestDiagnostics.landmarks?.extraction_error_frames ?? 0} extraction errors
                      </span>
                      <span>
                        Landmark smoothing: {latestDiagnostics.landmark_smoothing?.reason ?? 'unknown'}
                        {' · '}{latestDiagnostics.landmark_smoothing?.configuration?.method ?? '—'}
                        {latestDiagnostics.landmark_smoothing?.configuration?.method === 'ema'
                          ? ` · α ${latestDiagnostics.landmark_smoothing.configuration.alpha?.toFixed(2) ?? '—'}`
                          : ` · β ${latestDiagnostics.landmark_smoothing?.configuration?.beta?.toFixed(3) ?? '—'}`}
                        {' · '}cutoff {latestDiagnostics.landmark_smoothing?.configuration?.min_cutoff?.toFixed(2) ?? '—'}
                        {' · '}derivative cutoff {latestDiagnostics.landmark_smoothing?.configuration?.derivative_cutoff?.toFixed(2) ?? '—'}
                        {' · '}adjustment {latestDiagnostics.landmark_smoothing?.window_mean_absolute_adjustment?.toFixed(4) ?? '—'}
                        {' · '}smoothed parts {latestDiagnostics.landmark_smoothing?.smoothed_parts?.join(', ') || 'none'}
                      </span>
                      {latestDiagnostics.motion_gate && (
                        <span>
                          Sequence: {latestDiagnostics.motion_gate.state}
                          {' · '}movement {latestDiagnostics.motion_gate.movement_score?.toFixed(5) ?? '—'}
                          {' / start '}{latestDiagnostics.motion_gate.start_threshold?.toFixed(5) ?? '—'}
                          {' / stop '}{latestDiagnostics.motion_gate.stop_threshold?.toFixed(5) ?? '—'}
                          {' · '}inactive {latestDiagnostics.motion_gate.inactive_for_seconds?.toFixed(3) ?? '—'}s
                          {' · '}frames {latestDiagnostics.motion_gate.collected_frames ?? 0}
                          {' · '}inference {latestDiagnostics.motion_gate.inference_status ?? '—'}
                          {' · '}{latestDiagnostics.motion_gate.reason}
                        </span>
                      )}
                      {latestDiagnostics.tracking && (
                        <span>
                          Tracking: {latestDiagnostics.tracking.running_mode ?? '—'}
                          {' · '}{latestDiagnostics.tracking.backend ?? 'initializing'}
                          {' · '}timestamp {latestDiagnostics.tracking.timestamp_ms?.toFixed(1) ?? '—'}ms
                          {latestDiagnostics.tracking.timestamp_adjusted ? ' (adjusted)' : ''}
                        </span>
                      )}
                      <span>
                        Declared input: {JSON.stringify(latestDiagnostics.model_declared_input_spec ?? {})}
                      </span>
                      <span>
                        Temporal fit: {latestDiagnostics.temporal_resampling?.method ?? 'unknown'}
                        {latestDiagnostics.temporal_resampling?.duplicates_possible ? ' · duplication possible' : ''}
                        {latestDiagnostics.temporal_resampling?.interpolated ? ' · interpolated' : ''}
                      </span>
                      {latestDiagnostics.temporal_resampling?.model_preprocessing && (
                        <span>
                          Model temporal sampling: {latestDiagnostics.temporal_resampling.model_preprocessing.method};
                          {' '}{latestDiagnostics.temporal_resampling.model_preprocessing.input_frame_count ?? '—'}
                          {' → '}{latestDiagnostics.temporal_resampling.model_preprocessing.output_frame_count ?? '—'} frames;
                          {' '}{latestDiagnostics.temporal_resampling.model_preprocessing.interpolated_features
                            ? 'landmark features interpolated'
                            : latestDiagnostics.temporal_resampling.model_preprocessing.reason ?? 'not performed'}
                        </span>
                      )}
                      <span>
                        Identical consecutive images (possible capture repeats): {latestDiagnostics.identical_consecutive_frames ?? 0}
                      </span>
                      <span>
                        Windows: direct {latestDiagnostics.statistics?.model?.accepted_directly ?? 0},
                        {' '}after smoothing {latestDiagnostics.statistics?.model?.accepted_after_smoothing ?? 0},
                        {' '}suppressed {latestDiagnostics.statistics?.model?.suppressed ?? 0},
                        {' '}motion-gated {latestDiagnostics.statistics?.model?.motion_gate_suppressed_frames ?? 0},
                        {' '}model threshold rejected {latestDiagnostics.statistics?.model?.rejected_by_confidence_threshold ?? 0},
                        {' '}not accumulated by UI threshold {accumulatorThresholdRejections}
                      </span>
                      {latestDiagnostics.smoothing && (
                        <span>
                          Confirmation: {latestDiagnostics.smoothing.configuration?.mode ?? '—'}
                          {' · '}{latestDiagnostics.smoothing.reason ?? '—'}
                          {latestDiagnostics.smoothing.rank_consistency_score != null
                            ? ` · selected rank score ${latestDiagnostics.smoothing.rank_consistency_score}`
                            : ''}
                          {latestDiagnostics.smoothing.rank_consistency_scores
                            ? ` · candidate rank scores ${Object.entries(
                              latestDiagnostics.smoothing.rank_consistency_scores
                            ).map(([label, score]) => `${label}: ${score}`).join(', ')}`
                            : ''}
                        </span>
                      )}
                      <span>
                        Errors: preprocessing {latestDiagnostics.statistics?.model?.preprocessing_errors ?? 0},
                        {' '}inference {latestDiagnostics.statistics?.model?.inference_errors ?? 0},
                        {' '}frame decode {latestDiagnostics.statistics?.stream?.frame_decode_errors ?? 0},
                        {' '}landmark extraction {latestDiagnostics.statistics?.stream?.landmark_extraction_errors ?? 0}
                      </span>
                    </div>
                    <div className="diagnostic-candidates">
                      <strong>Raw candidates</strong>
                      {latestDiagnostics.raw_prediction?.top_candidates?.length ? (
                        <>
                          {latestDiagnostics.raw_prediction.top_candidates.map((candidate, index) => (
                            <span key={`${candidate.label}-${index}`}>
                              {candidate.arabic_label
                                ? `${candidate.arabic_label} (${candidate.label})`
                                : candidate.label}
                              {' '}{(candidate.confidence * 100).toFixed(1)}%
                            </span>
                          ))}
                          {!latestDiagnostics.raw_prediction.top_five_available && (
                            <span>Only model-returned candidates shown; full top five unavailable.</span>
                          )}
                        </>
                      ) : (
                        <span>Top-five scores unavailable; the raw prediction above is preserved as returned.</span>
                      )}
                    </div>
                  </>
                ) : (
                  <p>Diagnostics will appear after the first live inference window.</p>
                )}
              </details>

              {Object.entries(manualCandidateChoices).map(([modelId, choices]) => (
                <div className="manual-candidate-panel" key={modelId}>
                  <div className="manual-candidate-heading">
                    <strong>Shared top-five choices · {modelId}</strong>
                    <span>Choose one to add it to the sentence text.</span>
                  </div>
                  {choices.length > 0 ? (
                    <div className="manual-candidate-options">
                      {choices.map((candidate) => {
                        return (
                          <button
                            key={candidate.label}
                            className="manual-candidate-option"
                            dir="auto"
                            disabled={manualSelectionPendingModel === modelId}
                            onClick={() => {
                              const socket = wsRef.current;
                              if (!socket || socket.readyState !== WebSocket.OPEN) {
                                setManualCandidateError(
                                  'Live recognition is not connected; the selection was not added.'
                                );
                                return;
                              }
                              try {
                                setManualCandidateError(null);
                                setManualSelectionPendingModel(modelId);
                                socket.send(JSON.stringify({
                                  type: 'manual_candidate_selection',
                                  model_id: modelId,
                                  label: candidate.label,
                                }));
                              } catch (error) {
                                setManualSelectionPendingModel(null);
                                setManualCandidateError(
                                  error instanceof Error
                                    ? error.message
                                    : 'Could not send the manual candidate selection.'
                                );
                              }
                            }}
                          >
                            <span>{candidate.arabic_label
                              ? `${candidate.arabic_label} (${candidate.label})`
                              : candidate.label}</span>
                            <small>#{candidate.previous_rank ?? '?'} → #{candidate.current_rank ?? candidate.rank ?? '?'}</small>
                          </button>
                        );
                      })}
                    </div>
                  ) : (
                    <span className="manual-candidate-waiting">
                      Waiting for a candidate to appear in consecutive top-five lists.
                    </span>
                  )}
                  {manualSelectionPendingModel === modelId && (
                    <span className="manual-candidate-waiting" role="status">
                      Saving the selection to both text sequences...
                    </span>
                  )}
                  {manualCandidateError && (
                    <span className="manual-candidate-error" role="alert">
                      {manualCandidateError}
                    </span>
                  )}
                </div>
              ))}

              {/* === 1b. TOP-5 CANDIDATES PANEL === */}
              {predictions.length > 0 && predictions[0]?.top_candidates && predictions[0].top_candidates!.length > 0 && (
                <div className="candidates-panel">
                  <div className="candidates-header">
                    <span>Top-5 Candidate Signs</span>
                    <span>Model: {predictions[0].model_id}</span>
                  </div>
                  {predictions[0].top_candidates!.map((cand, idx) => (
                    <div key={idx} className="candidate-row">
                      <span className={`candidate-rank ${idx === 0 ? 'rank-1' : ''}`}>#{idx + 1}</span>
                      <span className="candidate-label" dir="auto">
                        {cand.arabic_label ? `${cand.arabic_label} (${cand.label})` : cand.label}
                      </span>
                      <div className="candidate-bar-wrapper">
                        <div
                          className={`candidate-bar-fill ${idx === 0 ? 'rank-1' : ''}`}
                          style={{ width: `${Math.min(100, Math.max(0, (cand.confidence ?? 0) * 100))}%` }}
                        />
                      </div>
                      <span className="candidate-score">{((cand.confidence ?? 0) * 100).toFixed(1)}%</span>
                    </div>
                  ))}
                </div>
              )}

              {/* === 1c. GEMINI SEMANTIC DECISION PANEL === */}
              <div className={`gemini-panel ${geminiEnabled ? 'active' : ''}`}>
                <div className="gemini-header">
                  <div className="gemini-title-group">
                    <Sparkles size={18} style={{ color: '#a78bfa' }} />
                    <span style={{ fontWeight: 600, fontSize: '0.9rem', color: '#e2e8f0' }}>Gemini Semantic Evaluator</span>
                    <span className="gemini-badge">AI Layer</span>
                    {geminiStatus?.has_api_key ? (
                      <span style={{ fontSize: '0.68rem', color: '#34d399', fontWeight: 600 }}>● KEY SET</span>
                    ) : (
                      <span style={{ fontSize: '0.68rem', color: '#f87171', fontWeight: 600 }}>● NO API KEY</span>
                    )}
                    {geminiStatus?.avg_latency_ms > 0 && (
                      <span style={{ fontSize: '0.68rem', color: '#94a3b8' }}>{geminiStatus.avg_latency_ms}ms avg</span>
                    )}
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
                    <label className="gemini-toggle-switch" title="Enable or disable Gemini semantic evaluation layer">
                      <input
                        type="checkbox"
                        checked={geminiEnabled}
                        onChange={(e) => handleToggleGemini(e.target.checked)}
                        className="toggle-checkbox"
                      />
                      <span style={{ fontSize: '0.8rem', color: '#94a3b8' }}>
                        {geminiEnabled ? 'ON' : 'OFF'}
                      </span>
                    </label>
                    <button
                      className="btn btn-secondary"
                      onClick={handleTestGemini}
                      disabled={isTestingGemini}
                      style={{ padding: '0.3rem 0.6rem', fontSize: '0.75rem' }}
                    >
                      {isTestingGemini ? <RefreshCw className="spin" size={13} /> : <Settings2 size={13} />}
                      <span>Test Key</span>
                    </button>
                  </div>
                </div>

                {geminiTestMsg && (
                  <div style={{ fontSize: '0.78rem', color: geminiTestMsg.includes('uccessful') ? '#34d399' : '#f87171', paddingLeft: '0.25rem' }}>
                    {geminiTestMsg}
                  </div>
                )}

                {latestGeminiEvaluation && geminiEnabled && (
                  <div className="gemini-decision-card">
                    <div className="gemini-comparison-grid">
                      <div className="comparison-box">
                        <div className="comparison-label">Vision Model Top Pick</div>
                        <div className="comparison-val" dir="auto">{latestGeminiEvaluation.vision_top || '—'}</div>
                        <div className="comparison-sub">highest confidence candidate</div>
                      </div>
                      <div className="comparison-box gemini-pick">
                        <div className="comparison-label">Gemini Validated Pick</div>
                        <div className="comparison-val" dir="auto">
                          {latestGeminiEvaluation.abstain
                            ? '(Abstained)'
                            : latestGeminiEvaluation.selected_candidate || '—'}
                        </div>
                        <div className="comparison-sub">
                          {latestGeminiEvaluation.gemini_evaluated
                            ? `${latestGeminiEvaluation.latency_ms}ms`
                            : 'not evaluated yet'}
                          {latestGeminiEvaluation.abstain ? ' · abstained' : ''}
                        </div>
                      </div>
                    </div>
                    {latestGeminiEvaluation.reasoning && (
                      <div className="gemini-reasoning">{latestGeminiEvaluation.reasoning}</div>
                    )}
                    {latestGeminiEvaluation.gemini_error && (
                      <div className="gemini-reasoning" role="status">{latestGeminiEvaluation.gemini_error}</div>
                    )}
                  </div>
                )}

                {!geminiStatus?.has_api_key && (
                  <div style={{ fontSize: '0.78rem', color: '#94a3b8' }}>
                    Set <code>GEMINI_API_KEY</code> in your backend environment to enable semantic reasoning.
                  </div>
                )}
              </div>

              {/* === 2. ARABIC TEXT & SENTENCE ACCUMULATOR BAR === */}
              <div className="text-accumulator-card">
                <div className="accumulator-header">
                  <div className="accumulator-title">
                    <Sparkles size={18} className="accent-icon" />
                    <span>شريط النص المكتمل (Sentence & Character Accumulator)</span>
                  </div>
                  <div className="accumulator-toggles">
                    <label className="toggle-label" title="تفعيل أو إيقاف التجميع التلقائي للحروف">
                      <input
                        type="checkbox"
                        checked={isAccumulatorActive}
                        onChange={(e) => setIsAccumulatorActive(e.target.checked)}
                      />
                      <span>تجميع تلقائي</span>
                    </label>
                  </div>
                </div>

                {/* Arabic Text Display Bar */}
                <div className="text-display-bar" dir="rtl">
                  {accumulatedText ? (
                    <span className="accumulated-content">{accumulatedText}</span>
                  ) : (
                    <span className="accumulated-placeholder">
                      الحروف والكلمات المكتشفة ستظهر هنا تلقائياً...
                    </span>
                  )}
                </div>

                {backendSequenceText && (
                  <div style={{ fontSize: '0.82rem', opacity: 0.85, marginBottom: '0.5rem' }} dir="rtl">
                    <strong>تسلسل الخادم (Backend Sequence):</strong> {backendSequenceText}
                  </div>
                )}

                {/* Text Action Toolbar */}
                <div className="text-actions-bar">
                  <button
                    className="btn btn-secondary btn-action-tool"
                    onClick={() => setAccumulatedText(prev => prev + ' ')}
                    title="إضافة مسافة بين الكلمات (Spacebar shortcut)"
                  >
                    <span>مسافة (Space)</span>
                  </button>

                  <button
                    className="btn btn-secondary btn-action-tool"
                    onClick={() => setAccumulatedText(prev => prev.slice(0, -1))}
                    title="مسح آخر حرف (Backspace shortcut)"
                  >
                    <Delete size={15} />
                    <span>مسح حرف</span>
                  </button>

                  <button
                    className="btn btn-secondary btn-action-tool"
                    onClick={() => {
                      setAccumulatedText('');
                      setBackendSequenceText('');
                      if (sessionId) {
                        fetch(`/api/recognition/sequence/${sessionId}`, { method: 'DELETE' }).catch(() => {});
                      }
                    }}
                    disabled={!accumulatedText && !backendSequenceText}
                    title="مسح كل النص المجمع"
                  >
                    <Trash2 size={15} />
                    <span>مسح الكل</span>
                  </button>

                  <button
                    className="btn btn-secondary btn-action-tool"
                    onClick={handleCopyText}
                    disabled={!accumulatedText}
                    title="نسخ النص إلى الحافظة"
                  >
                    {copied ? <Check size={15} className="text-success" /> : <Copy size={15} />}
                    <span>{copied ? 'تم النسخ!' : 'نسخ النص'}</span>
                  </button>

                  <button
                    className="btn btn-primary btn-action-tool"
                    onClick={handleSpeakArabic}
                    disabled={!accumulatedText}
                    title="نطق الجملة بالعربية (Text-to-Speech)"
                  >
                    <Volume2 size={15} />
                    <span>نطق (TTS)</span>
                  </button>
                </div>

                {/* Integrated TTS Control Panel */}
                <TTSControlPanel
                  text={accumulatedText}
                  label="نطق النص / Text-to-Speech Engine"
                  editable={true}
                  onTextChange={setAccumulatedText}
                  compact={false}
                />
              </div>
        </section>

        {/* Right Column: Model Selection, Sliding Window Controls & Output */}
        <section className="results-section">

          {/* Model Selection Panel */}
          {models.length > 0 && (
            <div className="model-selector-card">
              <div className="model-selector-header">
                <div className="model-selector-title">
                  <Sliders size={18} className="selector-icon" />
                  <h3>Active Model Selection</h3>
                </div>
                <div className="model-selector-actions">
                  <button
                    className="btn-action"
                    onClick={() => selectOnlyModel('custom_esl_lstm')}
                    disabled={isLoadingModels || !models.some((model) => model.id === 'custom_esl_lstm')}
                    title="Select the 56-class model whose labels match data/videos. This is a dataset-fit baseline, not an accuracy guarantee."
                  >
                    56-Class ESL Baseline
                  </button>
                  <button
                    className={`btn-action ${isAllActive ? 'btn-action-active' : ''}`}
                    onClick={selectAllModels}
                    disabled={isLoadingModels}
                    title="Load and run all available models. This can take longer and use substantially more CPU/GPU memory."
                  >
                    Run All Models
                  </button>
                </div>
              </div>

              <div className="model-status-banner">
                {isLoadingModels ? (
                  <span className="banner-text filtered-active">
                    <RefreshCw className="spin" size={14} /> Loading selected model weights…
                  </span>
                ) : isAllActive ? (
                  <span className="banner-text all-active">
                    <CheckCircle size={14} /> Running <strong>all available models</strong>
                  </span>
                ) : (
                  <span className="banner-text filtered-active">
                    <CheckSquare size={14} /> Running <strong>{activeCount} of {models.length}</strong> selected model(s)
                  </span>
                )}
              </div>
              {modelSelectionError && (
                <div className="alert alert-error" role="alert">
                  <AlertCircle size={16} />
                  <span>{modelSelectionError}</span>
                </div>
              )}
              <p className="field-desc">
                Unselected models stay unloaded. Selecting one loads its checkpoint; input modality and target tensor shape remain model-defined.
              </p>

              <div className="control-bar" style={{ marginBottom: '0.75rem', flexWrap: 'wrap' }}>
                <input
                  type="search"
                  value={catalogIdFilter}
                  onChange={(event) => setCatalogIdFilter(event.target.value)}
                  placeholder="Filter by model ID or name"
                  className="text-input"
                  style={{ minWidth: '220px' }}
                />
                <select value={catalogInputFilter} onChange={(event) => setCatalogInputFilter(event.target.value)} className="select-input">
                  <option value="all">All input types</option>
                  <option value="video">Video-based</option>
                  <option value="landmark">Landmark-based</option>
                  <option value="frame">Single-frame</option>
                </select>
                <select value={catalogDataFilter} onChange={(event) => setCatalogDataFilter(event.target.value)} className="select-input">
                  <option value="all">All data types</option>
                  <option value="raw_video">Raw video</option>
                  <option value="hand_landmarks">Hand landmarks</option>
                  <option value="full_body_landmarks">Full-body landmarks</option>
                  <option value="hand_and_body_landmarks">Hand and body landmarks</option>
                  <option value="extracted_features">Extracted features</option>
                </select>
                <select value={catalogDeviceFilter} onChange={(event) => setCatalogDeviceFilter(event.target.value)} className="select-input">
                  <option value="all">All devices</option>
                  <option value="cpu">CPU</option>
                  <option value="gpu">GPU</option>
                  <option value="cpu_or_gpu">CPU/GPU</option>
                </select>
                <select value={catalogTaskFilter} onChange={(event) => setCatalogTaskFilter(event.target.value)} className="select-input">
                  <option value="all">All tasks</option>
                  <option value="character">Character recognition</option>
                  <option value="word">Word recognition</option>
                  <option value="text">Text/sentence recognition</option>
                  <option value="sign">Sign recognition</option>
                </select>
                <select value={catalogStatusFilter} onChange={(event) => setCatalogStatusFilter(event.target.value)} className="select-input">
                  <option value="all">All statuses</option>
                  <option value="active">Active</option>
                  <option value="loaded">Loaded</option>
                  <option value="ready">Ready</option>
                  <option value="not_loaded">Not loaded</option>
                  <option value="load_failed">Failed to load</option>
                  <option value="unavailable">Unavailable</option>
                </select>
              </div>

              <div className="model-list">
                {filteredCatalogModels.map(m => {
                  const active = isModelActive(m.id);
                  const landmarkParts = m.landmarks && m.landmarks.length > 0
                    ? m.landmarks.join(', ')
                    : 'None (Raw Video)';
                  const stateLabel = m.status === 'not_loaded'
                    ? 'NOT LOADED'
                    : m.loaded === false
                      ? 'UNAVAILABLE'
                      : active
                        ? 'ACTIVE'
                        : 'READY';

                  return (
                    <div
                      key={m.id}
                      className={`model-card-item ${active ? 'item-active' : 'item-inactive'}`}
                      onClick={() => {
                        if (!isLoadingModels) toggleModel(m.id);
                      }}
                      title={m.error ?? ''}
                    >
                      <div className="model-card-left">
                        <button
                          className="checkbox-btn"
                          disabled={isLoadingModels}
                          onClick={(e) => {
                            e.stopPropagation();
                            toggleModel(m.id);
                          }}
                          title={active ? 'Deactivate model' : 'Activate model'}
                        >
                          {active ? (
                            <CheckSquare size={18} className="icon-checked" />
                          ) : (
                            <SquareIcon size={18} className="icon-unchecked" />
                          )}
                        </button>
                        <div className="model-info-block">
                          <div className="model-title-row">
                            <span className="model-name">{m.name || m.id}</span>
                            <span className={`state-badge ${active && m.loaded !== false ? 'state-active' : 'state-disabled'}`}>
                              {stateLabel}
                            </span>
                          </div>
                          <div className="model-details-row">
                            <span className="tech-badge id-badge">ID: {m.id}</span>
                            <span className="tech-badge input-badge">Input: {m.input || 'frame'}</span>
                            <span className="tech-badge part-badge">Data: {landmarkParts}</span>
                            {m.device && (
                              <span className="tech-badge spec-badge">Device: {m.device.toUpperCase()}</span>
                            )}
                            {m.load_duration_ms != null && (
                              <span className="tech-badge spec-badge">Load: {m.load_duration_ms} ms</span>
                            )}
                            {m.parameter_count && (
                              <span className="tech-badge spec-badge">Params: {m.parameter_count}</span>
                            )}
                            {m.architecture && (
                              <span className="tech-badge spec-badge" title={m.architecture}>
                                Arch: {m.architecture}
                              </span>
                            )}
                            {m.input_spec && (
                              <span
                                className="tech-badge spec-badge"
                                title={`Dynamic Spec: Min ${m.input_spec.min_frames} frames, Target ${m.input_spec.target_frames ?? 'any'} frames${m.input_spec.spatial_size ? ` @ ${m.input_spec.spatial_size[0]}x${m.input_spec.spatial_size[1]}` : ''}`}
                              >
                                T: {m.input_spec.min_frames}→{m.input_spec.target_frames ?? 'any'}
                                {m.input_spec.spatial_size ? ` @ ${m.input_spec.spatial_size[0]}×${m.input_spec.spatial_size[1]}` : ''}
                              </span>
                            )}
                          </div>
                        </div>
                      </div>

                      <div className="model-card-right">
                        <button
                          className="btn-solo"
                          disabled={isLoadingModels}
                          onClick={(e) => {
                            e.stopPropagation();
                            selectOnlyModel(m.id);
                          }}
                          title={`Run ONLY ${m.name || m.id}`}
                        >
                          Only This
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* === 3. SLIDING WINDOW & TEMPORAL DISPLACEMENT CONTROLS === */}
          <div className="window-controls-card">
            <div className="window-controls-header">
              <div className="window-controls-title">
                <Settings2 size={18} className="controls-icon" />
                <h3>Sliding Window & Adaptive Movement</h3>
              </div>
            </div>

            <div className="controls-grid">
              <div className="control-field full-width">
                <label className="field-title" htmlFor="window-model-select">Window settings apply to model:</label>
                <select
                  id="window-model-select"
                  value={windowModelId}
                  onChange={(event) => void handleWindowModelChange(event.target.value)}
                >
                  {models.map((model) => (
                    <option key={model.id} value={model.id}>{model.name ?? model.id}</option>
                  ))}
                </select>
                <p className="field-desc">Every other model keeps its configured window and input requirements.</p>
                {windowConfigError && <p className="field-desc">{windowConfigError}</p>}
              </div>
              <div className="control-field full-width">
                <h4>Uploaded-video window mode per model</h4>
                <p className="field-desc">
                  These settings affect uploaded videos only. A model can bypass windows only when its
                  architecture explicitly accepts a continuous sequence.
                </p>
                {models.filter((model) => model.supports_sliding_window).map((model) => {
                  const enabled = slidingWindowByModel[model.id]
                    ?? (model.sliding_window_enabled !== false);
                  const canUseContinuousInput = Boolean(model.continuous_input);
                  return (
                    <div className="control-label-row" key={model.id}>
                      <label className="field-title">
                        <input
                          type="checkbox"
                          className="toggle-checkbox"
                          aria-label={`${model.name || model.id} sliding-window processing`}
                          checked={enabled}
                          disabled={!canUseContinuousInput}
                          onChange={(event) => setSlidingWindowByModel((previous) => ({
                            ...previous,
                            [model.id]: event.target.checked,
                          }))}
                        />
                        {model.name || model.id}
                      </label>
                      <span className="field-desc">
                        {enabled
                          ? 'Sliding windows enabled'
                          : `Continuous ${model.continuous_input} input`}
                      </span>
                      {!canUseContinuousInput && (
                        <p className="field-desc">
                          Fixed-window input required
                          {model.input_spec?.target_frames
                            ? ` (${model.input_spec.target_frames} model frames)`
                            : ''}; bypass is unsupported.
                        </p>
                      )}
                    </div>
                  );
                })}
                <p className="field-desc">
                  Models using individual frames already run frame-by-frame and have no sliding window to disable.
                </p>
              </div>
              {windowModelId === 'karsl502' && (
                <div className="control-field full-width">
                  <label className="field-title" htmlFor="karsl-recognition-mode">KARSL/502 recognition mode</label>
                  <select
                    id="karsl-recognition-mode"
                    value={karslRecognitionMode}
                    onChange={(event) => void handleKarslRecognitionMode(
                      event.target.value as 'automatic' | 'characters' | 'words'
                    )}
                    className="select-input"
                  >
                    <option value="automatic">Automatic (characters and words)</option>
                    <option value="characters">Characters only</option>
                    <option value="words">Words only</option>
                  </select>
                  <p className="field-desc">
                    Applies during backend output decoding. Automatic remains the default.
                  </p>
                </div>
              )}
              {/* Force Binary Variable: Jump on Detection */}
              <div className="control-field full-width highlight-field">
                <div className="control-label-row">
                  <label htmlFor="jump-toggle" className="field-title">
                    <FastForward size={16} />
                    <span>Jump on Detection (قفز النافذة عند التحقق)</span>
                  </label>
                  <input
                    type="checkbox"
                    id="jump-toggle"
                    className="toggle-checkbox"
                    checked={jumpOnDetection}
                    onChange={(e) => handleUpdateWindowParam('jump_on_detection', e.target.checked)}
                  />
                </div>
                <p className="field-desc">
                  {jumpOnDetection
                    ? '✓ مفعل: عند تأكيد أي إشارة، تقفز النافذة الجديدة فوراً إلى نهاية النافذة السابقة (تجنباً للتكرار).'
                    : '✗ معطل: تستمر النافذة بالانزلاق تدريجياً بمقدار الإزاحة (Displacement) إطاراً بإطار.'}
                </p>
              </div>

              <div className="control-field full-width">
                <div className="control-label-row">
                  <label className="field-title" htmlFor="transition-skip-frames">
                    Ignore transition frames after a confirmed sign
                  </label>
                  <span className="field-val">
                    {ignoreAfterDetectionFrames} frames (~{(ignoreAfterDetectionFrames / Math.max(1, fps)).toFixed(2)}s)
                  </span>
                </div>
                <input
                  id="transition-skip-frames"
                  type="range"
                  min={1}
                  max={15}
                  step={1}
                  value={ignoreAfterDetectionFrames}
                  onChange={(event) => handleUpdateWindowParam(
                    'ignore_after_detection_frames',
                    event.target.value
                  )}
                />
                <p className="field-desc">
                  After this model confirms a sign, its window is cleared and the next N received frames are ignored.
                  The tracker keeps running; 0 disables the pause.
                </p>
              </div>

              {/* Variable 1: FPS (Frames Per Second) */}
              <div className="control-field">
                <div className="control-label-row">
                  <label className="field-title">معدل الإطارات (FPS):</label>
                  <span className="field-val">{fps} fps</span>
                </div>
                <input
                  type="range"
                  min="5"
                  max="30"
                  step="1"
                  value={fps}
                  onChange={(e) => handleUpdateWindowParam('fps', e.target.value)}
                  className="slider-input"
                />
              </div>

              {/* Variable 2: Window Width in Seconds */}
              <div className="control-field">
                <div className="control-label-row">
                  <label className="field-title">عرض النافذة (Duration):</label>
                  <span className="field-val">{windowSeconds.toFixed(1)}s ({Math.round(windowSeconds * fps)} frames)</span>
                </div>
                <input
                  type="range"
                  min="0.5"
                  max="4.0"
                  step="0.1"
                  value={windowSeconds}
                  onChange={(e) => handleUpdateWindowParam('window_seconds', e.target.value)}
                  className="slider-input"
                />
              </div>

              {/* Variable 3: Displacement (Frames shifted when scanning) */}
              <div className="control-field">
                <div className="control-label-row">
                  <label className="field-title">إزاحة المسح (Displacement):</label>
                  <span className="field-val">{displacement} frame(s)</span>
                </div>
                <input
                  type="range"
                  min="1"
                  max="15"
                  step="1"
                  value={displacement}
                  onChange={(e) => handleUpdateWindowParam('displacement', e.target.value)}
                  className="slider-input"
                />
              </div>

              {/* Variable 4: Confidence Threshold */}
              <div className="control-field">
                <div className="control-label-row">
                  <label className="field-title">حد الثقة (Min Conf · confidence mode):</label>
                  <span className="field-val">{(confidenceThreshold * 100).toFixed(0)}%</span>
                </div>
                <input
                  type="range"
                  min="0.30"
                  max="0.95"
                  step="0.05"
                  value={confidenceThreshold}
                  onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
                  disabled={predictionConfirmationMode !== 'confidence_threshold'}
                  className="slider-input"
                />
              </div>
            </div>
          </div>

          {/* Historical Recognition Output Card */}
          <div className="results-card">
            <div className="results-header">
              <h2>Historical Predictions Stream</h2>
              {predictions.length > 0 && (
                <button className="btn-text" onClick={() => setPredictions([])}>
                  Clear
                </button>
              )}
            </div>

            {(noModelMessage || modelCount === 0) ? (
              <div className="no-model-box">
                <AlertCircle size={32} className="no-model-icon" />
                <h3>No model yet trained.</h3>
                <p>
                  The media platform, frame sampler, MediaPipe Holistic landmark extraction, and sliding-window
                  buffers are fully operational.
                </p>
              </div>
            ) : predictions.length === 0 ? (
              <div className="empty-results">
                <p>Waiting for frames or video input...</p>
              </div>
            ) : (
              <div className="predictions-list">
                {predictions.map((pred, i) => (
                  <div
                    key={i}
                    className={`prediction-item status-${
                      pred.extra?.evaluation_state === 'pending'
                        ? 'evaluating'
                        : pred.status.toLowerCase()
                    }`}
                  >
                    <div className="pred-top">
                      <span className={`badge badge-${
                        pred.extra?.evaluation_state === 'pending'
                          ? 'evaluating'
                          : pred.status.toLowerCase()
                      }`}>
                        {pred.extra?.evaluation_state === 'pending'
                          ? `EVALUATING (${
                              typeof pred.extra.votes === 'number' ? pred.extra.votes : 0
                            }/${
                              typeof pred.extra.required_votes === 'number'
                                ? pred.extra.required_votes
                                : 0
                            })`
                          : pred.status}
                      </span>
                      {pred.confidence !== null && pred.confidence !== undefined && (
                        <span className="pred-conf">{(pred.confidence * 100).toFixed(1)}%</span>
                      )}
                    </div>
                    <div className="pred-label" dir="rtl">
                      {pred.label ? (
                        <strong>{pred.label}</strong>
                      ) : pred.extra?.evaluation_state === 'pending'
                        && typeof pred.extra.top_candidate === 'string' ? (
                        <strong>{pred.extra.top_candidate}</strong>
                      ) : pred.status === 'ERROR' ? (
                        <em>(Model unavailable)</em>
                      ) : (
                        <em>(No sign detected)</em>
                      )}
                    </div>
                    {pred.error_message && (
                      <div className="pred-error">{pred.error_message}</div>
                    )}
                    <div className="pred-meta">
                      {pred.model_id && <span>Model: {pred.model_id}</span>}
                      {pred.timestamp && <span>Time: {pred.timestamp.toFixed(2)}s</span>}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>
      </main>
      )}

      {/* Page 2: Video-Based Learning / Model Adaptation */}
      {currentPage === 'learning' && (
        <div className="page-container">
          <VideoLearningPage />
        </div>
      )}

      {/* Page 3: Model Evaluation & Benchmark */}
      {currentPage === 'evaluation' && (
        <div className="page-container">
          <EvaluationPage />
        </div>
      )}

      {currentPage === 'karsl' && <KArSLToolsPage />}

    </div>
  );
}

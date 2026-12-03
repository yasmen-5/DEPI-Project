import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  CheckCircle,
  Cpu,
  Database,
  Play,
  RefreshCw,
  Save,
  Sparkles,
  Square,
  Trash2,
  Upload,
} from 'lucide-react';

interface TrainingSample {
  sample_id: string;
  label: string;
  algorithm?: string;
  created_at: number;
  original_filename: string;
  source_frames: number;
}

interface MatchResult {
  matched: boolean;
  matched_label: string | null;
  threshold: number;
  training_examples_compared: number;
  best_match: {
    label: string;
    confidence: number;
  } | null;
  message?: string | null;
}

interface PlatformStatus {
  registered: boolean;
  active: boolean;
  model_id: string;
  class_count: number;
  total_examples: number;
  threshold: number;
}

interface CustomVideoModel {
  id: string;
  name: string;
  algorithm: string;
  classes: string[];
  training_samples: number;
  target_frames: number;
  confidence_threshold: number;
}

interface CustomPrediction {
  model_id: string;
  algorithm: string;
  label: string | null;
  confidence: number | null;
  status: string;
  top_candidates: Array<{ label: string; confidence: number; rank?: number }>;
  error_message?: string | null;
}

type VideoAction = 'adding' | 'matching' | 'testing-custom';

export default function VideoLearningPage() {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoPreview, setVideoPreview] = useState<string | null>(null);
  const [videoAction, setVideoAction] = useState<VideoAction>('adding');
  const [signLabel, setSignLabel] = useState('');
  const [confidenceThreshold, setConfidenceThreshold] = useState(0.6);
  const [customConfidenceThreshold, setCustomConfidenceThreshold] = useState(0.05);
  const [trainingSamples, setTrainingSamples] = useState<TrainingSample[]>([]);
  const [customModels, setCustomModels] = useState<CustomVideoModel[]>([]);
  const [selectedCustomModelId, setSelectedCustomModelId] = useState('');
  const [datasetRoot, setDatasetRoot] = useState<string | null>(null);
  const [platformStatus, setPlatformStatus] = useState<PlatformStatus | null>(null);
  const [isRecording, setIsRecording] = useState(false);
  const [isSaving, setIsSaving] = useState(false);
  const [isTesting, setIsTesting] = useState(false);
  const [isTogglingPlatform, setIsTogglingPlatform] = useState(false);
  const [deletingTarget, setDeletingTarget] = useState<string | null>(null);
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionMessage, setActionMessage] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<MatchResult | null>(null);
  const [customPrediction, setCustomPrediction] = useState<CustomPrediction | null>(null);
  const videoElementRef = useRef<HTMLVideoElement | null>(null);
  const previewUrlRef = useRef<string | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recordingChunksRef = useRef<Blob[]>([]);

  const loadTrainingSamples = useCallback(async () => {
    const response = await fetch('/api/learning/samples');
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not load saved training videos.');
    setTrainingSamples(data.samples || []);
    setDatasetRoot(data.dataset_root || null);
  }, []);

  const loadPlatformStatus = useCallback(async () => {
    const response = await fetch('/api/learning/platform-status');
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not load live recognition status.');
    setPlatformStatus(data);
  }, []);

  const loadCustomModels = useCallback(async () => {
    const response = await fetch('/api/evaluation/custom-models');
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not load custom classifiers.');
    const models: CustomVideoModel[] = data.models || [];
    setCustomModels(models);
    setSelectedCustomModelId((current) => models.some((model) => model.id === current) ? current : (models[0]?.id || ''));
  }, []);

  useEffect(() => {
    loadTrainingSamples().catch((error) => {
      setActionError(error instanceof Error ? error.message : 'Could not load saved training videos.');
    });
    loadPlatformStatus().catch((error) => {
      setActionError(error instanceof Error ? error.message : 'Could not load live recognition status.');
    });
    loadCustomModels().catch((error) => {
      setActionError(error instanceof Error ? error.message : 'Could not load custom classifiers.');
    });
  }, [loadCustomModels, loadPlatformStatus, loadTrainingSamples]);

  useEffect(() => () => {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop();
    cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
  }, []);

  const setSelectedVideo = (file: File | null) => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    previewUrlRef.current = file ? URL.createObjectURL(file) : null;
    setVideoFile(file);
    setVideoPreview(previewUrlRef.current);
    setActionError(null);
    setActionMessage(null);
    setTestResult(null);
    setCustomPrediction(null);
  };

  const startRecording = async () => {
    setCameraError(null);
    setActionError(null);
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setCameraError('This browser does not support webcam recording.');
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });
      cameraStreamRef.current = stream;
      if (videoElementRef.current) {
        videoElementRef.current.srcObject = stream;
        await videoElementRef.current.play();
      }

      const mimeType = [
        'video/mp4;codecs=avc1',
        'video/mp4',
        'video/webm;codecs=vp8',
        'video/webm',
      ].find((type) => MediaRecorder.isTypeSupported(type));
      const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
      recordingChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) recordingChunksRef.current.push(event.data);
      };
      recorder.onstop = () => {
        const blob = new Blob(recordingChunksRef.current, { type: recorder.mimeType || 'video/webm' });
        if (blob.size > 0) {
          const extension = blob.type.includes('mp4') ? 'mp4' : 'webm';
          setSelectedVideo(new File([blob], `webcam-${Date.now()}.${extension}`, { type: blob.type }));
        } else {
          setCameraError('The browser produced an empty recording.');
        }
        stream.getTracks().forEach((track) => track.stop());
        cameraStreamRef.current = null;
        recorderRef.current = null;
        setIsRecording(false);
        if (videoElementRef.current) videoElementRef.current.srcObject = null;
      };
      recorder.onerror = () => {
        setCameraError('Webcam recording failed. Check camera permissions and try again.');
        if (recorder.state === 'recording') recorder.stop();
      };
      recorderRef.current = recorder;
      recorder.start(250);
      setIsRecording(true);
    } catch (error) {
      setCameraError(error instanceof Error ? error.message : 'Camera access failed.');
      cameraStreamRef.current?.getTracks().forEach((track) => track.stop());
      cameraStreamRef.current = null;
    }
  };

  const stopRecording = () => {
    if (recorderRef.current?.state === 'recording') recorderRef.current.stop();
  };

  const saveTrainingExample = async () => {
    if (!videoFile || !signLabel.trim()) {
      setActionError('Choose or record a video and enter its sign label.');
      return;
    }

    setIsSaving(true);
    setActionError(null);
    setActionMessage(null);
    const formData = new FormData();
    formData.append('file', videoFile);
    formData.append('label', signLabel.trim());
    try {
      const saveResponse = await fetch('/api/learning/samples', { method: 'POST', body: formData });
      const saveData = await saveResponse.json();
      if (!saveResponse.ok) throw new Error(saveData.detail || 'Could not save this training video.');
      setSelectedVideo(null);
      setSignLabel('');
      setActionMessage(`Saved "${saveData.sample.label}" to the shared training dataset. Train a custom model to use these videos for classification.`);
      await Promise.all([loadTrainingSamples(), loadPlatformStatus()]);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not save the sign example.');
      loadTrainingSamples().catch((loadError) => {
        setActionError((current) => `${current || 'Saving the sign example failed.'} Could not refresh saved videos: ${loadError instanceof Error ? loadError.message : 'unknown error'}`);
      });
    } finally {
      setIsSaving(false);
    }
  };

  const toggleContinuousRecognition = async () => {
    if (!platformStatus) return;
    setIsTogglingPlatform(true);
    setActionError(null);
    const thresholdChanged = platformStatus.active
      && Math.abs(platformStatus.threshold - confidenceThreshold) > 0.0001;
    const enable = !platformStatus.active || thresholdChanged;
    try {
      const response = await fetch('/api/learning/platform-toggle', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          enabled: enable,
          threshold: confidenceThreshold,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not update continuous recognition.');
      await loadPlatformStatus();
      if (enable) window.dispatchEvent(new Event('models-updated'));
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not update continuous recognition.');
    } finally {
      setIsTogglingPlatform(false);
    }
  };

  const testSelectedModel = async () => {
    if (!videoFile) {
      setActionError('Choose or record a video before testing.');
      return;
    }
    setIsTesting(true);
    setActionError(null);
    setTestResult(null);
    setCustomPrediction(null);
    const formData = new FormData();
    formData.append('file', videoFile);
    try {
      if (videoAction === 'testing-custom') {
        if (!selectedCustomModelId) throw new Error('Choose a trained custom classifier first.');
        formData.append('threshold', String(customConfidenceThreshold));
      } else {
        formData.append('threshold', String(confidenceThreshold));
      }
      const endpoint = videoAction === 'testing-custom'
        ? `/api/evaluation/custom-models/${encodeURIComponent(selectedCustomModelId)}/predict`
        : '/api/learning/match';
      const response = await fetch(endpoint, { method: 'POST', body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not compare this video with saved examples.');
      if (videoAction === 'testing-custom') setCustomPrediction(data);
      else setTestResult(data);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not compare this video with saved examples.');
    } finally {
      setIsTesting(false);
    }
  };

  const knownLabels = Array.from(new Set(trainingSamples.map((sample) => sample.label)));
  const samplesByLabel = knownLabels.map((label) => ({
    label,
    samples: trainingSamples.filter((sample) => sample.label === label),
  }));

  const deleteSavedSample = async (sample: TrainingSample) => {
    if (!window.confirm(`Delete the saved video "${sample.original_filename}"?`)) return;
    setDeletingTarget(sample.sample_id);
    setActionError(null);
    try {
      const response = await fetch(`/api/learning/samples/${encodeURIComponent(sample.sample_id)}`, { method: 'DELETE' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not delete the saved video.');
      await Promise.all([loadTrainingSamples(), loadPlatformStatus()]);
      setActionMessage(`Deleted saved video "${sample.original_filename}".`);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not delete the saved video.');
    } finally {
      setDeletingTarget(null);
    }
  };

  const deleteDatasetClass = async (label: string, count: number) => {
    if (!window.confirm(`Delete all ${count} saved video${count === 1 ? '' : 's'} for "${label}"?`)) return;
    setDeletingTarget(`class:${label}`);
    setActionError(null);
    try {
      const response = await fetch(`/api/learning/samples/classes/${encodeURIComponent(label)}`, { method: 'DELETE' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not delete this dataset class.');
      await Promise.all([loadTrainingSamples(), loadPlatformStatus()]);
      setActionMessage(`Deleted class "${label}" and ${data.deleted_samples} saved video${data.deleted_samples === 1 ? '' : 's'}.`);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not delete this dataset class.');
    } finally {
      setDeletingTarget(null);
    }
  };

  const deleteAllTrainingSamples = async () => {
    if (!trainingSamples.length || !window.confirm(`Delete all ${trainingSamples.length} saved training videos? Trained model checkpoints will remain.`)) return;
    setDeletingTarget('all');
    setActionError(null);
    try {
      const response = await fetch('/api/learning/samples', { method: 'DELETE' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not clear the saved-video dataset.');
      await Promise.all([loadTrainingSamples(), loadPlatformStatus()]);
      setActionMessage(`Deleted ${data.deleted_samples} saved training video${data.deleted_samples === 1 ? '' : 's'}. Trained classifier checkpoints were not changed.`);
    } catch (error) {
      setActionError(error instanceof Error ? error.message : 'Could not clear the saved-video dataset.');
    } finally {
      setDeletingTarget(null);
    }
  };

  return (
    <div className="learning-page-wrapper" style={{ padding: '2rem', maxWidth: '1200px', margin: '0 auto' }}>
      <header style={{ marginBottom: '1.5rem' }}>
        <h1 style={{ fontSize: '1.75rem', fontWeight: 700, margin: 0, display: 'flex', alignItems: 'center', gap: '0.65rem' }}>
          <Sparkles className="text-primary" size={26} />
          <span>Video Training & Recognition</span>
        </h1>
        <p style={{ color: 'var(--text-secondary)', marginTop: '0.4rem', fontSize: '0.92rem' }}>
          Build one shared labeled video dataset, train a custom classifier with your chosen algorithm, and test that exact checkpoint on a new video.
        </p>
      </header>

      <section
        className="card"
        style={{
          background: 'var(--bg-card)',
          borderRadius: '12px',
          border: '1px solid var(--border)',
          padding: '1.5rem',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '1rem', flexWrap: 'wrap', marginBottom: '1.25rem', padding: '0.85rem', borderRadius: '8px', background: 'rgba(15, 23, 42, 0.65)' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '0.7rem' }}>
            <Cpu size={20} className="text-primary" />
            <div>
              <strong>Continuous recognition</strong>
              <div style={{ color: 'var(--text-secondary)', fontSize: '0.8rem', marginTop: '0.2rem' }}>
                {platformStatus?.active
                  ? `Enabled · ${platformStatus.total_examples} examples · live confidence ${(platformStatus.threshold * 100).toFixed(0)}% · 30-frame landmark windows`
                  : `Disabled · ${trainingSamples.length} saved videos available`}
              </div>
            </div>
          </div>
          <button
            className={`btn ${platformStatus?.active && Math.abs(platformStatus.threshold - confidenceThreshold) <= 0.0001 ? 'btn-danger' : 'btn-primary'}`}
            type="button"
            onClick={toggleContinuousRecognition}
            disabled={
              isTogglingPlatform
              || !platformStatus
              || (!platformStatus.active && platformStatus.total_examples === 0)
            }
          >
            {isTogglingPlatform ? <RefreshCw className="spin" size={16} /> : <CheckCircle size={16} />}
            <span>
              {platformStatus?.active
                ? Math.abs(platformStatus.threshold - confidenceThreshold) > 0.0001
                  ? 'Apply live confidence threshold'
                  : 'Disable in recognition platform'
                : 'Enable continuous recognition'}
            </span>
          </button>
        </div>
        <h2 style={{ fontSize: '1.15rem', fontWeight: 600, margin: '0 0 0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
          <Database size={18} className="text-primary" />
          Video acquisition
        </h2>
        <p style={{ color: 'var(--text-secondary)', margin: '0 0 1rem', fontSize: '0.85rem' }}>
          Saved videos are model-independent training data. Choose an action to add data, compare with the simple similarity matcher, or test a trained custom classifier.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: '1.25rem' }}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            <div>
              <label className="field-title" htmlFor="video-action">Video action</label>
              <select
                id="video-action"
                value={videoAction}
                onChange={(event) => {
                  setVideoAction(event.target.value as VideoAction);
                  setActionError(null);
                  setActionMessage(null);
                  setTestResult(null);
                  setCustomPrediction(null);
                }}
                className="select-input"
              >
                <option value="adding">Add labeled video to training examples</option>
                <option value="matching">Quick similarity match against saved examples</option>
                <option value="testing-custom">Test a trained custom classifier</option>
              </select>
            </div>

            {videoAction === 'adding' ? (
              <>
                <p style={{ color: 'var(--text-secondary)', margin: 0, fontSize: '0.85rem' }}>
                  This video is added to the shared dataset. Select the algorithm and train a custom model on the Evaluation page.
                </p>
              </>
            ) : videoAction === 'matching' ? (
              <div>
                <div style={{ marginTop: '0.85rem' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label className="field-title" htmlFor="recognition-threshold">Minimum match confidence</label>
                    <strong style={{ color: '#38bdf8', fontSize: '0.85rem' }}>
                      {(confidenceThreshold * 100).toFixed(0)}%
                    </strong>
                  </div>
                  <input
                    id="recognition-threshold"
                    type="range"
                    min="0"
                    max="0.95"
                    step="0.05"
                    value={confidenceThreshold}
                    onChange={(event) => setConfidenceThreshold(Number(event.target.value))}
                    style={{ accentColor: '#3b82f6', width: '100%', cursor: 'pointer' }}
                  />
                  <small style={{ color: 'var(--text-secondary)' }}>
                    Below this value, the backend returns “No sign detected.”
                  </small>
                </div>
              </div>
            ) : (
              <>
                <div>
                  <label className="field-title" htmlFor="custom-classifier-select">Trained custom classifier</label>
                  <select
                    id="custom-classifier-select"
                    value={selectedCustomModelId}
                    onChange={(event) => {
                      const selected = customModels.find((model) => model.id === event.target.value);
                      setSelectedCustomModelId(event.target.value);
                      if (selected) setCustomConfidenceThreshold(selected.confidence_threshold);
                      setCustomPrediction(null);
                    }}
                    className="select-input"
                  >
                    {customModels.length === 0 && <option value="">No custom classifiers trained yet</option>}
                    {customModels.map((model) => (
                      <option key={model.id} value={model.id}>
                        {model.name} · {model.algorithm}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <label className="field-title" htmlFor="custom-model-threshold">Model confidence threshold</label>
                    <strong style={{ color: '#38bdf8', fontSize: '0.85rem' }}>
                      {(customConfidenceThreshold * 100).toFixed(0)}%
                    </strong>
                  </div>
                  <input
                    id="custom-model-threshold"
                    type="range"
                    min="0"
                    max="0.95"
                    step="0.05"
                    value={customConfidenceThreshold}
                    onChange={(event) => setCustomConfidenceThreshold(Number(event.target.value))}
                    style={{ accentColor: '#3b82f6', width: '100%', cursor: 'pointer' }}
                  />
                </div>
                {customModels.length === 0 && (
                  <small style={{ color: 'var(--text-secondary)' }}>
                    Train a KNN, SVM, MLP, similarity, or Decision Tree model on the Evaluation page first.
                  </small>
                )}
              </>
            )}

            <div className="upload-dropzone" style={{ minHeight: '110px' }}>
              <input
                type="file"
                id="dataset-sample-input"
                accept="video/mp4,video/webm,video/avi,video/quicktime,video/x-matroska"
                className="file-input"
                onChange={(event) => setSelectedVideo(event.target.files?.[0] ?? null)}
              />
              <label htmlFor="dataset-sample-input" className="file-label">
                <Upload size={26} />
                <span>{videoFile ? videoFile.name : 'Choose a video'}</span>
                <small>MP4, WebM, AVI, MOV, or MKV</small>
              </label>
            </div>
            <div style={{ display: 'flex', gap: '0.6rem', flexWrap: 'wrap' }}>
              <button className="btn btn-secondary" type="button" onClick={startRecording} disabled={isRecording || isSaving || isTesting}>
                <Camera size={16} /><span>Record with camera</span>
              </button>
              <button className="btn btn-secondary" type="button" onClick={stopRecording} disabled={!isRecording}>
                <Square size={15} /><span>Stop recording</span>
              </button>
            </div>
            {cameraError && (
              <div className="alert alert-error" style={{ fontSize: '0.85rem' }}>
                <AlertCircle size={16} /><span>{cameraError}</span>
              </div>
            )}
            {videoFile && videoPreview && (
              <video
                key={videoPreview}
                ref={videoElementRef}
                src={videoPreview}
                controls
                playsInline
                style={{ width: '100%', maxHeight: '260px', background: '#000', borderRadius: '8px' }}
              />
            )}
            {!videoFile && (
              <video
                ref={videoElementRef}
                autoPlay
                muted
                playsInline
                style={{
                  display: isRecording ? 'block' : 'none',
                  width: '100%',
                  maxHeight: '260px',
                  background: '#000',
                  borderRadius: '8px',
                }}
              />
            )}
          </div>

          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.85rem' }}>
            {videoAction === 'adding' && (
              <>
                <label className="field-title" htmlFor="dataset-sample-label">Sign class label</label>
                <input
                  id="dataset-sample-label"
                  type="text"
                  list="known-sign-classes"
                  value={signLabel}
                  onChange={(event) => setSignLabel(event.target.value)}
                  placeholder="e.g. مرحبا or hello"
                  dir="auto"
                  className="text-input"
                />
                <datalist id="known-sign-classes">
                  {knownLabels.map((label) => <option key={label} value={label} />)}
                </datalist>
              </>
            )}

            <button
              className="btn btn-primary"
              type="button"
              onClick={videoAction === 'adding' ? saveTrainingExample : testSelectedModel}
              disabled={
                isSaving
                || isTesting
                || isRecording
                || !videoFile
                || (videoAction === 'testing-custom' && !selectedCustomModelId)
                || (videoAction === 'adding' && !signLabel.trim())
              }
              style={{ justifyContent: 'center', padding: '0.65rem' }}
            >
              {(isSaving || isTesting)
                ? <RefreshCw className="spin" size={16} />
                : videoAction === 'adding' ? <Save size={16} /> : <Play size={16} />}
              <span>
                {isSaving
                  ? 'Saving labeled example...'
                  : isTesting
                    ? videoAction === 'testing-custom' ? 'Testing custom classifier...' : 'Comparing with saved examples...'
                    : videoAction === 'adding'
                      ? 'Save labeled example'
                      : videoAction === 'testing-custom' ? 'Test selected custom model' : 'Match against training videos'}
              </span>
            </button>

            {actionError && (
              <div className="alert alert-error" style={{ fontSize: '0.85rem' }}>
                <AlertCircle size={16} /><span>{actionError}</span>
              </div>
            )}
            {actionMessage && (
              <div className="alert alert-success" style={{ fontSize: '0.85rem' }}>
                <CheckCircle size={16} /><span>{actionMessage}</span>
              </div>
            )}

            {videoAction === 'adding' && datasetRoot && (
              <div style={{ padding: '0.75rem', borderRadius: '8px', background: 'rgba(15, 23, 42, 0.65)', color: '#cbd5e1', fontSize: '0.8rem', overflowWrap: 'anywhere' }}>
                <strong>Saved examples:</strong> {trainingSamples.length} videos across {knownLabels.length} sign classes
              </div>
            )}

            {videoAction === 'matching' && testResult && (
              <div style={{ padding: '1rem', borderRadius: '8px', background: 'rgba(15, 23, 42, 0.65)' }}>
                <strong>{testResult.matched ? `Matched sign: ${testResult.matched_label}` : 'No sign detected'}</strong>
                <div style={{ marginTop: '0.35rem', color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                  Compared against {testResult.training_examples_compared} saved videos · minimum confidence {(testResult.threshold * 100).toFixed(0)}%
                </div>
                {testResult.best_match && (
                  <div style={{ marginTop: '0.6rem', color: testResult.matched ? '#34d399' : '#fbbf24' }}>
                    {testResult.matched ? testResult.best_match.label : 'Best candidate below threshold'}
                    {' · '}{(testResult.best_match.confidence * 100).toFixed(1)}% similarity
                  </div>
                )}
                {!testResult.best_match && <p style={{ marginBottom: 0 }}>{testResult.message || 'No saved examples are available.'}</p>}
              </div>
            )}
            {videoAction === 'testing-custom' && customPrediction && (
              <div style={{ padding: '1rem', borderRadius: '8px', background: 'rgba(15, 23, 42, 0.65)' }}>
                <strong>
                  {customPrediction.status === 'DETECTED'
                    ? `Predicted sign: ${customPrediction.label}`
                    : customPrediction.status === 'ERROR'
                      ? 'Custom model inference failed'
                      : 'No sign detected'}
                </strong>
                <div style={{ marginTop: '0.35rem', color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                  {customPrediction.algorithm} · {customPrediction.model_id}
                  {customPrediction.confidence != null && ` · confidence ${(customPrediction.confidence * 100).toFixed(1)}%`}
                </div>
                {customPrediction.error_message && (
                  <div className="alert alert-error" style={{ marginTop: '0.5rem' }}>{customPrediction.error_message}</div>
                )}
                {customPrediction.top_candidates.length > 0 && (
                  <div style={{ marginTop: '0.6rem', display: 'flex', flexDirection: 'column', gap: '0.2rem' }}>
                    {customPrediction.top_candidates.slice(0, 5).map((candidate) => (
                      <div key={candidate.label} style={{ color: 'var(--text-secondary)', fontSize: '0.82rem' }}>
                        {candidate.rank ? `${candidate.rank}. ` : ''}{candidate.label} · {(candidate.confidence * 100).toFixed(1)}%
                      </div>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </section>

      <section
        className="card"
        style={{
          background: 'var(--bg-card)',
          borderRadius: '12px',
          border: '1px solid var(--border)',
          padding: '1.5rem',
        }}
      >
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
          <div>
            <h2 style={{ fontSize: '1.15rem', fontWeight: 600, margin: 0, display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Database size={18} className="text-primary" />
              Saved video dataset
            </h2>
            <p style={{ color: 'var(--text-secondary)', margin: '0.4rem 0 0', fontSize: '0.82rem' }}>
              {trainingSamples.length} videos across {knownLabels.length} classes
              {datasetRoot ? ` · ${datasetRoot}` : ''}
            </p>
          </div>
          <button
            className="btn btn-secondary"
            type="button"
            onClick={deleteAllTrainingSamples}
            disabled={trainingSamples.length === 0 || deletingTarget !== null}
          >
            {deletingTarget === 'all' ? <RefreshCw className="spin" size={15} /> : <Trash2 size={15} />}
            <span>{deletingTarget === 'all' ? 'Deleting dataset...' : 'Delete all videos'}</span>
          </button>
        </div>
        {trainingSamples.length === 0 ? (
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem', marginBottom: 0 }}>
            No saved training videos. Add a labeled video above to create a dataset.
          </p>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: '0.8rem', marginTop: '1rem' }}>
            {samplesByLabel.map(({ label, samples }) => (
              <div key={label} style={{ border: '1px solid rgba(255,255,255,0.12)', borderRadius: '8px', padding: '0.85rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '0.75rem', flexWrap: 'wrap' }}>
                  <strong dir="auto">{label} · {samples.length} video{samples.length === 1 ? '' : 's'}</strong>
                  <button
                    className="btn btn-secondary"
                    type="button"
                    onClick={() => deleteDatasetClass(label, samples.length)}
                    disabled={deletingTarget !== null}
                  >
                    {deletingTarget === `class:${label}` ? <RefreshCw className="spin" size={14} /> : <Trash2 size={14} />}
                    <span>Delete class</span>
                  </button>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: '0.4rem', marginTop: '0.6rem' }}>
                  {samples.map((sample) => (
                    <div
                      key={sample.sample_id}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: '0.75rem',
                        flexWrap: 'wrap',
                        padding: '0.45rem 0.6rem',
                        borderRadius: '6px',
                        background: 'rgba(15,23,42,0.4)',
                      }}
                    >
                      <span style={{ fontSize: '0.82rem', overflowWrap: 'anywhere' }}>
                        {sample.original_filename} · {sample.source_frames} frames
                      </span>
                      <button
                        className="btn btn-secondary"
                        type="button"
                        onClick={() => deleteSavedSample(sample)}
                        disabled={deletingTarget !== null}
                        aria-label={`Delete ${sample.original_filename}`}
                      >
                        {deletingTarget === sample.sample_id ? <RefreshCw className="spin" size={14} /> : <Trash2 size={14} />}
                        <span>Delete video</span>
                      </button>
                    </div>
                  ))}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}

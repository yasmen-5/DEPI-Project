import React, { useState, useEffect, useCallback } from 'react';
import { BarChart3, Play, RefreshCw, AlertCircle, CheckCircle, Cpu, Trash2 } from 'lucide-react';

interface EvalModel {
  id: string;
  name: string;
  family: string;
  input_type: string;
  target_frames?: number | null;
  spatial_size?: [number, number] | null;
}

interface CustomModel {
  id: string;
  name: string;
  algorithm: string;
  classes: string[];
  training_samples: number;
  target_frames: number;
  confidence_threshold: number;
  evaluation_accuracy: number | null;
  evaluation_method: string;
}

interface BenchmarkMetrics {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  avg_latency_ms: number;
  total_samples: number;
  evaluated_samples: number;
  error_count: number;
  classes?: string[];
  per_class?: Record<string, { precision: number; recall: number; f1: number; support: number }>;
}

export default function EvaluationPage() {
  const [evalModels, setEvalModels] = useState<EvalModel[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>('all');
  const [datasetPath, setDatasetPath] = useState<string>('data/videos');
  const [maxSamples, setMaxSamples] = useState<number>(30);
  const [isBenchmarking, setIsBenchmarking] = useState<boolean>(false);
  const [benchmarkResult, setBenchmarkResult] = useState<Record<string, BenchmarkMetrics> | null>(null);
  const [benchmarkErr, setBenchmarkErr] = useState<string | null>(null);

  // Training state
  const [trainModelId, setTrainModelId] = useState<string>('custom_svm');
  const [trainDisplayName, setTrainDisplayName] = useState<string>('Custom SVM');
  const [classifierType, setClassifierType] = useState<string>('svm');
  const [knnNeighbors, setKnnNeighbors] = useState<number>(5);
  const [svmC, setSvmC] = useState<number>(10);
  const [svmKernel, setSvmKernel] = useState<string>('rbf');
  const [treeMaxDepth, setTreeMaxDepth] = useState<string>('');
  const [minSamplesLeaf, setMinSamplesLeaf] = useState<number>(1);
  const [mlpHidden, setMlpHidden] = useState<string>('128,64');
  const [targetFrames, setTargetFrames] = useState<number>(30);
  const [confidenceThreshold, setConfidenceThreshold] = useState<number>(0.05);
  const [trainDataPath, setTrainDataPath] = useState<string>('');
  const [isTraining, setIsTraining] = useState<boolean>(false);
  const [trainResult, setTrainResult] = useState<any>(null);
  const [trainErr, setTrainErr] = useState<string | null>(null);
  const [customModels, setCustomModels] = useState<CustomModel[]>([]);
  const [deletingModelId, setDeletingModelId] = useState<string | null>(null);
  const [customModelErr, setCustomModelErr] = useState<string | null>(null);

  const fetchEvalModels = useCallback(async () => {
    try {
      const res = await fetch('/api/evaluation/models');
      if (res.ok) {
        const data = await res.json();
        setEvalModels(data.models || []);
      }
    } catch {
      // Ignore
    }
  }, []);

  const fetchCustomModels = useCallback(async () => {
    const response = await fetch('/api/evaluation/custom-models');
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not load custom classifiers.');
    setCustomModels(data.models || []);
  }, []);

  useEffect(() => {
    fetchEvalModels();
    fetchCustomModels().catch((error) => {
      setCustomModelErr(error instanceof Error ? error.message : 'Could not load custom classifiers.');
    });
    fetch('/api/learning/samples')
      .then(async (res) => {
        if (!res.ok) return;
        const data = await res.json();
        if (typeof data.dataset_root === 'string') {
          setTrainDataPath((current) => current || data.dataset_root);
        }
      })
      .catch(() => undefined);
  }, [fetchCustomModels, fetchEvalModels]);

  const handleRunBenchmark = async () => {
    if (!datasetPath.trim()) {
      setBenchmarkErr('Please enter a valid dataset path (e.g. data/videos).');
      return;
    }
    setIsBenchmarking(true);
    setBenchmarkErr(null);
    setBenchmarkResult(null);

    try {
      const res = await fetch('/api/evaluation/benchmark', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: selectedModel,
          dataset_path: datasetPath.trim(),
          max_samples: maxSamples > 0 ? maxSamples : null,
        }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Benchmark failed.');
      setBenchmarkResult(data.results || {});
    } catch (err: any) {
      setBenchmarkErr(err.message || 'Benchmark request failed.');
    } finally {
      setIsBenchmarking(false);
    }
  };

  const handleTrainClassifier = async () => {
    if (!trainModelId.trim() || !trainDataPath.trim()) {
      setTrainErr('Please enter a model ID and a saved-video dataset folder or landmark file path.');
      return;
    }
    setIsTraining(true);
    setTrainErr(null);
    setTrainResult(null);

    try {
      const res = await fetch('/api/evaluation/train-joblib', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: trainModelId.trim(),
          display_name: trainDisplayName.trim() || undefined,
          data_path: trainDataPath.trim(),
          classifier_type: classifierType,
          n_neighbors: knnNeighbors,
          svm_c: svmC,
          svm_kernel: svmKernel,
          max_depth: classifierType === 'decision_tree' && treeMaxDepth.trim() ? Number(treeMaxDepth) : null,
          min_samples_leaf: minSamplesLeaf,
          target_frames: targetFrames,
          confidence_threshold: confidenceThreshold,
          mlp_hidden: mlpHidden.split(',').map((value) => Number(value.trim())).filter((value) => Number.isInteger(value) && value > 0),
          register_live: true,
        }),
      });

      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Training failed.');
      setTrainResult(data);
      await Promise.all([fetchEvalModels(), fetchCustomModels()]);
    } catch (err: any) {
      setTrainErr(err.message || 'Training request failed.');
    } finally {
      setIsTraining(false);
    }
  };

  const handleDeleteCustomModel = async (model: CustomModel) => {
    if (!window.confirm(`Delete custom model "${model.name}" and its saved checkpoint?`)) return;
    setDeletingModelId(model.id);
    setCustomModelErr(null);
    try {
      const response = await fetch(`/api/evaluation/custom-models/${encodeURIComponent(model.id)}`, { method: 'DELETE' });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Could not delete the custom classifier.');
      await Promise.all([fetchCustomModels(), fetchEvalModels()]);
    } catch (error) {
      setCustomModelErr(error instanceof Error ? error.message : 'Could not delete the custom classifier.');
    } finally {
      setDeletingModelId(null);
    }
  };

  const productionModels = evalModels.filter((model) => model.family !== 'custom_video_classifier');

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
      {/* Card 1: Benchmark Models on Test Dataset */}
      <div className="upload-card">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
          <BarChart3 size={20} />
          <h3 style={{ margin: 0 }}>Model Evaluation & Benchmarking</h3>
        </div>
        <p style={{ fontSize: '0.85rem', opacity: 0.85, marginTop: 0 }}>
          Evaluate model accuracy, macro precision, recall, F1-score, and latency across labeled datasets.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '0.75rem', marginTop: '0.75rem' }}>
          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>
              Target Model:
            </label>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
              }}
            >
              <option value="all">All Production Models</option>
              {productionModels.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name || m.id} ({m.input_type})
                </option>
              ))}
            </select>
          </div>

          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>
              Dataset Folder or File Path:
            </label>
            <input
              type="text"
              value={datasetPath}
              onChange={(e) => setDatasetPath(e.target.value)}
              placeholder="e.g. data/videos or dataset.json"
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
                boxSizing: 'border-box',
              }}
            />
          </div>

          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>
              Max Samples (0 for all):
            </label>
            <input
              type="number"
              value={maxSamples}
              onChange={(e) => setMaxSamples(Number(e.target.value))}
              min="1"
              max="1000"
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
                boxSizing: 'border-box',
              }}
            />
          </div>
        </div>

        <div className="control-bar" style={{ marginTop: '1rem' }}>
          <button className="btn btn-primary" onClick={handleRunBenchmark} disabled={isBenchmarking}>
            {isBenchmarking ? <RefreshCw className="spin" size={16} /> : <Play size={16} />}
            <span>{isBenchmarking ? 'Running Benchmark...' : 'Run Benchmark'}</span>
          </button>
        </div>

        {benchmarkErr && (
          <div className="alert alert-error" style={{ marginTop: '0.75rem' }}>
            <AlertCircle size={16} />
            <span>{benchmarkErr}</span>
          </div>
        )}

        {/* Benchmark Results Display */}
        {benchmarkResult && (
          <div style={{ marginTop: '1rem', display: 'flex', flexDirection: 'column', gap: '0.75rem' }}>
            {Object.keys(benchmarkResult).length === 0 ? (
              <p style={{ opacity: 0.8 }}>No evaluations produced for the chosen dataset.</p>
            ) : (
              Object.entries(benchmarkResult).map(([mid, m]) => (
                <div
                  key={mid}
                  style={{
                    padding: '0.75rem 1rem',
                    borderRadius: '8px',
                    border: '1px solid rgba(255,255,255,0.12)',
                    background: 'rgba(15,23,42,0.4)',
                  }}
                >
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <strong>{mid}</strong>
                    <span style={{ fontSize: '0.8rem', opacity: 0.75 }}>
                      {m.evaluated_samples} samples evaluated ({m.avg_latency_ms.toFixed(1)} ms/sample)
                    </span>
                  </div>

                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '0.5rem', marginTop: '0.5rem', textAlign: 'center' }}>
                    <div style={{ padding: '0.4rem', borderRadius: '4px', background: 'rgba(255,255,255,0.05)' }}>
                      <small style={{ opacity: 0.7 }}>Accuracy</small>
                      <div style={{ fontWeight: 600, color: '#10b981' }}>{(m.accuracy * 100).toFixed(1)}%</div>
                    </div>
                    <div style={{ padding: '0.4rem', borderRadius: '4px', background: 'rgba(255,255,255,0.05)' }}>
                      <small style={{ opacity: 0.7 }}>Precision</small>
                      <div style={{ fontWeight: 600 }}>{(m.precision_macro * 100).toFixed(1)}%</div>
                    </div>
                    <div style={{ padding: '0.4rem', borderRadius: '4px', background: 'rgba(255,255,255,0.05)' }}>
                      <small style={{ opacity: 0.7 }}>Recall</small>
                      <div style={{ fontWeight: 600 }}>{(m.recall_macro * 100).toFixed(1)}%</div>
                    </div>
                    <div style={{ padding: '0.4rem', borderRadius: '4px', background: 'rgba(255,255,255,0.05)' }}>
                      <small style={{ opacity: 0.7 }}>F1 Score</small>
                      <div style={{ fontWeight: 600, color: '#3b82f6' }}>{(m.f1_macro * 100).toFixed(1)}%</div>
                    </div>
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </div>

      {/* Card 2: Train independent video classifiers */}
      <div className="upload-card">
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.75rem' }}>
          <Cpu size={20} />
          <h3 style={{ margin: 0 }}>Train Custom Video Classifier</h3>
        </div>
        <p style={{ fontSize: '0.85rem', opacity: 0.85, marginTop: 0 }}>
          Choose a custom algorithm independently of the production-model benchmark above. Training uses the shared saved-video dataset and ordered landmark frames; each trained model has its own checkpoint and can be tested from Video Training &amp; Recognition.
        </p>
        <p style={{ fontSize: '0.8rem', opacity: 0.75, marginTop: '-0.35rem' }}>
          Cosine similarity can train from one labeled video; KNN, SVM, MLP, and Decision Tree require at least two sign classes.
        </p>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: '0.75rem', marginTop: '0.75rem' }}>
          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Model ID:</label>
            <input
              type="text"
              value={trainModelId}
              onChange={(e) => setTrainModelId(e.target.value)}
              placeholder="e.g. custom_svm_v2"
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
                boxSizing: 'border-box',
              }}
            />
          </div>

          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Display Name:</label>
            <input
              type="text"
              value={trainDisplayName}
              onChange={(e) => setTrainDisplayName(e.target.value)}
              placeholder="e.g. My Custom SVM"
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
                boxSizing: 'border-box',
              }}
            />
          </div>

          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Algorithm:</label>
            <select
              value={classifierType}
              onChange={(e) => setClassifierType(e.target.value)}
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
              }}
            >
              <option value="knn">K-Nearest Neighbors (KNN)</option>
              <option value="svm">Support Vector Machine (svm)</option>
              <option value="mlp">Multi-Layer Perceptron (mlp)</option>
              <option value="similarity">Cosine similarity (nearest saved example)</option>
              <option value="decision_tree">Decision Tree</option>
            </select>
          </div>

          {classifierType === 'knn' && (
            <div>
              <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Neighbors (K):</label>
              <input type="number" min="1" max="50" value={knnNeighbors}
                onChange={(e) => setKnnNeighbors(Math.max(1, Number(e.target.value) || 1))}
                style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)', boxSizing: 'border-box' }} />
            </div>
          )}
          {classifierType === 'svm' && (
            <>
              <div>
                <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>SVM C:</label>
                <input type="number" min="0.01" step="0.1" value={svmC}
                  onChange={(e) => setSvmC(Math.max(0.01, Number(e.target.value) || 0.01))}
                  style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)', boxSizing: 'border-box' }} />
              </div>
              <div>
                <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>SVM Kernel:</label>
                <select value={svmKernel} onChange={(e) => setSvmKernel(e.target.value)}
                  style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)' }}>
                  <option value="rbf">RBF</option>
                  <option value="linear">Linear</option>
                  <option value="poly">Polynomial</option>
                </select>
              </div>
            </>
          )}
          {classifierType === 'decision_tree' && (
            <div>
              <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Maximum tree depth (blank for unlimited):</label>
              <input type="number" min="1" max="100" value={treeMaxDepth}
                onChange={(e) => setTreeMaxDepth(e.target.value)}
                style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)', boxSizing: 'border-box' }} />
              <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', margin: '0.5rem 0 0.25rem' }}>Minimum samples per leaf:</label>
              <input type="number" min="1" max="50" value={minSamplesLeaf}
                onChange={(e) => setMinSamplesLeaf(Math.max(1, Number(e.target.value) || 1))}
                style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)', boxSizing: 'border-box' }} />
            </div>
          )}
          {classifierType === 'mlp' && (
            <div>
              <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Hidden layers (comma-separated):</label>
              <input type="text" value={mlpHidden} onChange={(e) => setMlpHidden(e.target.value)}
                placeholder="128,64"
                style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)', boxSizing: 'border-box' }} />
            </div>
          )}

          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Temporal input window:</label>
            <select
              value={targetFrames}
              onChange={(e) => setTargetFrames(Number(e.target.value))}
              style={{ width: '100%', padding: '0.5rem', borderRadius: '6px', background: 'rgba(15,23,42,0.6)', color: 'inherit', border: '1px solid rgba(255,255,255,0.15)' }}
            >
              <option value={15}>15 frames (1 second at 15 FPS)</option>
              <option value={20}>20 frames (1.33 seconds at 15 FPS)</option>
              <option value={30}>30 frames (2 seconds at 15 FPS)</option>
            </select>
          </div>
          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Prediction confidence threshold: {(confidenceThreshold * 100).toFixed(0)}%</label>
            <input
              type="range"
              min="0"
              max="0.95"
              step="0.05"
              value={confidenceThreshold}
              onChange={(e) => setConfidenceThreshold(Number(e.target.value))}
              style={{ width: '100%', accentColor: '#3b82f6' }}
            />
          </div>

          <div>
            <label style={{ fontSize: '0.8rem', opacity: 0.8, display: 'block', marginBottom: '0.25rem' }}>Saved Video Dataset Folder or Landmark File:</label>
            <input
              type="text"
              value={trainDataPath}
              onChange={(e) => setTrainDataPath(e.target.value)}
              placeholder="data/training_samples or a landmark .json/.npz file"
              style={{
                width: '100%',
                padding: '0.5rem',
                borderRadius: '6px',
                background: 'rgba(15,23,42,0.6)',
                color: 'inherit',
                border: '1px solid rgba(255,255,255,0.15)',
                boxSizing: 'border-box',
              }}
            />
          </div>
        </div>

        <div className="control-bar" style={{ marginTop: '1rem' }}>
          <button className="btn btn-primary" onClick={handleTrainClassifier} disabled={isTraining}>
            {isTraining ? <RefreshCw className="spin" size={16} /> : <Play size={16} />}
            <span>{isTraining ? 'Training Model...' : 'Train Custom Model'}</span>
          </button>
        </div>

        {trainErr && (
          <div className="alert alert-error" style={{ marginTop: '0.75rem' }}>
            <AlertCircle size={16} />
            <span>{trainErr}</span>
          </div>
        )}

        {trainResult && (
          <div className="alert" style={{ marginTop: '0.75rem', color: '#10b981', display: 'flex', flexDirection: 'column', gap: '0.25rem' }}>
            <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
              <CheckCircle size={16} />
              <span>
                Model trained successfully!
                {trainResult.test_accuracy == null
                  ? ` Training accuracy: ${(trainResult.train_accuracy * 100).toFixed(1)}%; held-out accuracy unavailable.`
                  : ` Cross-validation accuracy: ${(trainResult.test_accuracy * 100).toFixed(1)}%.`}
              </span>
            </div>
            {trainResult.registered_live && (
              <span style={{ fontSize: '0.8rem', color: '#93c5fd' }}>
                ✓ Hot-registered into live app as active model: <strong>{trainModelId}</strong>
              </span>
            )}
          </div>
        )}

        <div style={{ marginTop: '1.25rem', borderTop: '1px solid rgba(255,255,255,0.12)', paddingTop: '1rem' }}>
          <h4 style={{ margin: '0 0 0.6rem' }}>Your independently trained custom models</h4>
          <p style={{ fontSize: '0.82rem', opacity: 0.8, marginTop: 0 }}>
            These checkpoints are managed separately from the production-model benchmark list.
          </p>
          {customModelErr && (
            <div className="alert alert-error" style={{ marginBottom: '0.75rem' }}>
              <AlertCircle size={16} /><span>{customModelErr}</span>
            </div>
          )}
          {customModels.length === 0 ? (
            <p style={{ fontSize: '0.85rem', opacity: 0.75 }}>No custom classifier checkpoints have been trained yet.</p>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.55rem' }}>
              {customModels.map((model) => (
                <div
                  key={model.id}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    gap: '0.75rem',
                    flexWrap: 'wrap',
                    padding: '0.7rem 0.85rem',
                    borderRadius: '8px',
                    border: '1px solid rgba(255,255,255,0.12)',
                    background: 'rgba(15,23,42,0.4)',
                  }}
                >
                  <div>
                    <strong>{model.name}</strong>
                    <div style={{ fontSize: '0.8rem', opacity: 0.8, marginTop: '0.2rem' }}>
                      {model.algorithm} · {model.training_samples} videos · {model.classes.join(', ')} · {model.target_frames} frames
                      {model.evaluation_accuracy == null
                        ? ' · held-out accuracy unavailable'
                        : ` · CV ${(model.evaluation_accuracy * 100).toFixed(1)}%`}
                    </div>
                  </div>
                  <button
                    className="btn btn-secondary"
                    type="button"
                    onClick={() => handleDeleteCustomModel(model)}
                    disabled={deletingModelId === model.id}
                  >
                    {deletingModelId === model.id ? <RefreshCw className="spin" size={15} /> : <Trash2 size={15} />}
                    <span>{deletingModelId === model.id ? 'Deleting...' : 'Delete model'}</span>
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

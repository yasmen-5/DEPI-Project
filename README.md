# Egyptian Sign Language Recognition Platform

A modular, model-agnostic Egyptian Sign Language (ESL) recognition platform. It provides the full infrastructure for real-time camera streaming, temporal sliding-window inference, MediaPipe landmark extraction, multi-model session management, and a React frontend — without requiring any changes to the core pipeline when adding or swapping models.

The application folders (`backend`, `frontend`, and `training`) are under `Sign-language-recognition/`.

---

## Architecture Overview

The backend is a **FastAPI** application that handles video decoding, MediaPipe landmark extraction, temporal sliding-window buffering, multi-model inference, prediction smoothing, and WebSocket streaming — all from a unified, model-agnostic processing graph. No model-specific logic lives in the core pipeline; models are discovered, loaded, and wired automatically from a central configuration file.

### Processing Pipeline

```text
CAMERA STREAM (640×480 JPEG, ~15 fps)
           │
           ▼
  WebSocket /api/recognition/ws/{session_id}
           │
           ▼
  FRAME DECODER
  (base64 → RGB numpy array, resized to max dim 640)
           │
           ▼
  MEDIAPIPE HOLISTIC EXTRACTION  ◄── Runs once per received frame
  (pose + both hands landmarks)
           │
           ├──────────────────────────────────────────────────────────────────────┐
           │                                                                      │
           ▼  (landmark models)                                       (RGB models)▼
  ┌─── MODEL PROCESSING GRAPH (one per model per session) ──────────────────────────┐
  │                                                                                  │
  │   FRAME SAMPLER ──► SLIDING WINDOW BUFFER ──► INPUT ASSEMBLY ──► model.predict()│
  │   (interval=1)      (size=16, stride=4)       (frames or landmarks)              │
  └──────────────────────────────────────────────────────────────────────────────────┘
           │
           ▼
  PREDICTION SMOOTHER
                    (per-model top-five consensus by default; confidence threshold is optional)
           │
           ▼
  WebSocket  →  DETECTED / NOT_DETECTED / ERROR
```

For **video file upload** (`POST /api/recognition/predict-video`), the same graph runs over the full decoded frame list, with per-window predictions aggregated into a single result per model using confidence-weighted pooling (peak × 0.6 + mean × 0.4).

---

### Sliding Window

The sliding window is configured independently for each model in `Sign-language-recognition/backend/config/models.py`. The frontend starts with KArSL selected when it is ready; users can explicitly activate additional models. Window controls target only the model chosen in the window-settings selector, so one model's duration and stride do not silently change other models.

| Parameter | Default | Meaning |
|---|---|---|
| `size` | Per-model config | Number of items (frames or landmark extractions) in one window |
| `stride` / `displacement` | Per-model config | How many items to advance the buffer after each window is emitted |
| `window_seconds` | Per-model config | Physical duration of one window at the configured FPS |
| `fps` | Per-model config | Rate used to convert that model's window duration to frame counts |
| `jump_on_detection` | Per-model config | Whether that model flushes its buffer after a detection |

**How overlap works:**
After a window of 16 frames is emitted for inference, the buffer advances by `stride=4` frames, retaining the **12 most recent frames** as the prefix of the next window. Each new window therefore shares 75% of its frames with the previous one. A signing motion that spans more than a single window still produces consistent, overlapping evidence for the smoother to aggregate.

**What is never discarded:**
Frames are never dropped from the raw buffer between stride steps. Items are appended in order, and old items leave only when the configured window advances. If a model declares a fixed target length, its model-specific fitting step may resample the window before inference; minimum-frame requirements are enforced before that step.

**Optional transition skip:**
`ignore_after_detection_frames` is a per-model setting, defaulting to `0` (off). After that model emits a confirmed prediction, its graph clears the current window and ignores the configured number of incoming frames before collecting a new window. This discards sign-transition frames without pausing the shared MediaPipe tracker or affecting other models. The UI shows an approximate duration using the selected model FPS; the setting is counted in received frames and is bounded to 300.

---

### Multi-Model Concurrency

Selected registered models run sequentially within each frame's request cycle. The frontend defaults to one model to avoid unnecessary latency; users can explicitly activate additional models.

- **Live hand-presence gate:** The WebSocket currently extracts landmarks for every received frame so it can stop recognition immediately when the current frame has no hand. Those results are shared with model graphs that require landmarks; RGB-only models do not receive landmark coordinates as model input.
- **Independent per-model, per-session graphs:** Each model maintains its own `ProcessingGraph` inside the session. Graphs do not share buffer state. One model emitting a window does not affect another model's buffer.
- **Active model filtering:** The frontend posts selected model IDs to `POST /api/models/active`. The WebSocket handler skips graphs for inactive models entirely — no inference is spent on them. Selecting a model loads its weights before activation; select all explicitly to load every enabled model.
- **On-demand model loading:** By default, only KArSL-502 is loaded at startup, preserving the previous default recognition model. Other enabled models appear as `NOT LOADED` until selected; load failures and their reasons appear in the model panel. Set `ESL_STARTUP_MODEL=<model-id>` before launching to load a different single model at startup. Selecting all can make that selection request take longer and use more CPU/GPU memory; models still run sequentially.

---

### Session Isolation

Each browser tab establishes its own session via `POST /api/sessions`, receiving a unique `session_id` embedded in the WebSocket URL (`/api/recognition/ws/{session_id}`). Every model has an independent `ProcessingGraph` per session, created lazily on first use. Two tabs running simultaneously do not share any buffer state. The frontend resets the session before streaming after each WebSocket connection, preventing stale frames from a stopped/restarted camera from entering the next initial window. Sending `{"type": "reset"}` over the WebSocket clears all buffers and resets the smoother for that session only.

---

### Model Registration & Discovery

Models are declared entirely in **`Sign-language-recognition/backend/config/models.py`**. At startup, `ModelLoader` reads this file and registers each enabled model; only the configured startup model is imported and instantiated. Other model entry points and weights are loaded on first explicit selection, and a failed load is reported without replacing the current active model. **No model name, ID, or input type is hardcoded in the frontend** — the UI is built dynamically from the `GET /api/models` response. Each model's input modality and fixed tensor contract remain model-defined; the selected model's window controls do not rewrite another model's profile.

---

### Prediction Smoothing

The `LivePredictionSmoother` sits between raw model output and the WebSocket send call. Its default mode is `top5_consensus`: a candidate starts when it is that model's top prediction and is confirmed if it remains in that model's top five for the configured consecutive windows. Ranked candidates remain eligible in the consensus modes even when a model's own confidence threshold returns `NOT_DETECTED`; windows without ranked candidate evidence and inference errors are not treated as candidate windows. Alternatives are `manual_top5_intersection` (show the overlap between consecutive top-five lists and add only the user's chosen candidate to the text), `same_rank_consensus` (require a candidate to hold the same rank for consecutive windows), `rank_weighted_consensus` (sum rank points over consecutive windows, rank 1 = 5 through rank 5 = 1; confidence is not used), and `confidence_threshold` (accept immediately when the configured threshold is met). Confirmation state is isolated per model. A short motion pause that resumes before the inactivity timeout segments the frame buffer but preserves candidate-confirmation history; manual intersection choices remain available until replaced, selected, or the sequence closes. The frontend exposes the modes and relevant settings. Pending candidates are not automatically added to the sentence accumulator. The WebSocket accepts `prediction_confirmation_mode`, `confirmation_windows`, and `prediction_confidence_threshold` query parameters.

Each live inference payload includes a `diagnostics` object with the raw and smoothed decisions, suppression reason, available raw candidates, window timing and frame counts, the exact Python input shape passed to `predict()` and any prepared tensor shape exposed by the model, resampling details, landmark counts, reported camera settings, client media-timeline and server receive rates, consecutive pixel-identical frame counts, and per-model outcome/error counters. The frontend shows the latest diagnostics and lets you change the smoother settings; each inference diagnostic is also written to backend logs with the `[LIVE-DIAG]` prefix. Top-five candidate scores are reported only when supplied by the model.

KArSL-502 receives the full RGB source window, extracts its own pose/face/hand features, and uses TSN bin-center linear interpolation to prepare its `[1, 50, 736]` ONNX tensor. Its diagnostic reports these model-side feature-sampling steps separately from the graph's nearest-index temporal fit; a no-hand rejection reports the expected tensor shape but does not claim that ONNX inference ran.

The frontend's separate confidence setting controls whether accepted detections are added to the sentence accumulator; it does not change model predictions. The diagnostics panel reports these UI accumulator rejections separately from model confidence-threshold rejections.

Live MediaPipe coordinate smoothing is disabled by default. For the selected landmark model, the diagnostics panel can enable either an exponential moving average (`landmark_smoothing_alpha=0.6`) or the One Euro filter. Lower EMA alpha favors stability; higher alpha follows motion more closely. Landmark arrays retain their original shapes and point counts. Missing parts are not filled from previous frames; their history is cleared to avoid sending stale or fabricated coordinates. Smoothing can reduce jitter but also introduces some lag, so compare settings with real signing before choosing a production value.

The selected landmark model can alternatively use an optional One Euro filter, which adapts its smoothing cutoff to coordinate speed (`landmark_min_cutoff=1.0`, `landmark_beta=0.007`). Missing landmark parts clear their filter history. The live motion-gated sequence controller is enabled by default; static-pose recognition is separately configurable and disabled by default. Motion scores use stabilized hand landmarks and are normalized to a 15 FPS reference interval, so varying frame arrival rates do not directly change the configured threshold. Defaults are a 0.001 start threshold, 0.0005 stop threshold, two consecutive moving samples to start, and a 0.5-second inactivity timeout. Use the live movement diagnostics to tune these against real camera recordings; motion thresholds are not model confidence thresholds.

The MediaPipe Tasks Holistic detector runs in IMAGE mode, so frames are processed independently rather than with timestamp-aware Tasks video tracking. Live coordinates are normalized image-space x/y/z; no outlier rejection is applied by the extractor. The inference diagnostics report actual received/client media FPS and per-window frame duration separately from requested FPS. The optional filters do not interpolate or reuse missing landmarks.

The KArSL text-to-sign page can combine matched clips into one continuous video. Source clips are converted on demand to cached H.264/MP4 streams for browser compatibility; the original dataset assets are not modified.

### Collecting labeled training videos

The Video Learning page has a separate **Collect a labeled training video** workflow for webcam recordings and uploaded clips. Both enter `POST /api/learning/samples`: the source file is retained, a decoder-validated H.264 MP4 is placed directly at `data/training_samples/<label>/<sample-id>.mp4`, and the existing 30-frame/75-landmark prototype feature extraction is saved under a hidden per-class sidecar directory for diagnostics. Per-sample metadata records the label, original name, measured FPS/duration/dimensions, detected-landmark rates, and feature shape.

Collection does not update the prototype recognizer or modify/retrain production model weights. To train explicitly, use `python Sign-language-recognition/training/launch.py --model <model-id> --data-dir "data/training_samples"` with a model that supports a custom data root. The training launcher consumes the class-folder MP4s and applies the selected model's own training-time preprocessing; the saved prototype feature artifact is not substituted for that model-specific input pipeline. The launcher requires at least two classes and two videos per class for a held-out split. Existing **Add Example** remains a separate few-shot prototype update.

---

### Signer Framing Standardization

Training videos were recorded from a fixed camera position by a small number of signers. To reduce distribution shift between training and live inference, the platform applies **MediaPipe-based framing normalization**:

1. At the start of a training run, `get_or_build_signer_profile()` extracts a framing profile from a reference video and caches it in `data/cache/signer_framing_profile.json`.
2. `standardize_clip_framing()` uses that profile to crop and re-scale each training frame so the signer's shoulder width and vertical torso position are normalized to a consistent reference rectangle.
3. Live normalization runs only for models that explicitly set `standardize_framing: true`; it is not applied globally. Each model's training and inference preprocessing must be configured to match.

Rendered landmark overlays are separate from geometric framing. They are disabled unless a model explicitly sets `overlay: true`; no current model config opts in, because current RGB training pipelines use raw video frames.

---

### Training Launcher

`Sign-language-recognition/training/launch.py` is the single entry point for all training and fine-tuning. It never trains silently. It classifies each model as one of three states before doing anything:

| State | Condition | Action |
|---|---|---|
| `ALREADY_TRAINED` | Canonical checkpoint exists | Offers skip / fine-tune / train-from-scratch |
| `PREIMPLEMENTED_PRETRAINED` | External backbone exists, no ESL checkpoint yet | Asks for confirmation before fine-tuning |
| `NEW_FROM_SCRATCH` | No weights at all | Proceeds directly to training |

Each model writes its checkpoint to exactly one canonical path under `models/<id>/weights/`. The backend loads from that same path. There is no secondary checkpoint location. On retrain, the train/validation split seed is varied so the model sees a different data ordering each run.

The launcher accepts `--data-dir PATH` (default: `data/videos`) for a class-folder dataset
whose videos are arranged as `<data-dir>/<class>/*.mp4`. Prerequisite and class-count checks
use that selected root, and trainers with configurable dataset roots receive it directly.
Each class must have at least two videos so the trainer can form a genuine train/validation
split. The legacy `wlasl_i3d` and `openhands_stgcn` launcher paths cannot honor a custom root
yet, so the launcher rejects a custom `--data-dir` for those models instead of silently using
`data/videos`. Selecting a root changes the source directory only; it does not unify or rewrite
each model's own frame sampling and preprocessing contract.

The current `data/videos` root contains 56 class folders and 477 MP4 files; the training
split helper excludes unreadable videos and logs each excluded path. A recorded inventory
found one unreadable file (`data/videos/خطيبتي/khatbty_8602.mp4`) and no byte-identical
duplicates. The split is video-level, not signer-level: the directory tree has no verified
signer IDs, so validation accuracy is not evidence of signer-independent generalization.
The `data/raw/dataset - rebirth/dataset - rebirth` sign-video root has the same 56 folders
and 477 relative filenames; a SHA-256 comparison found every file byte-identical to
`data/videos`. It is therefore a duplicate copy, not additional signer diversity or
independent training data. The video lookup deduplicates these copies.

### Native KArSL-502 integration

KArSL-502 is registered as `karsl502` in the outer model registry. The original SLI frontend is not
mounted or embedded. The outer application owns the copied model at
`models/karsl502/weights/karsl502.onnx` and the mapping, 502 video clips, posters, and manifests at
`data/karsl502/assets/`; the clips are served from `/api/karsl/assets/`. The speech and text-to-sign
tools are native pages in the existing React application. Browser speech recognition depends on
browser support and microphone permission; speech synthesis uses the existing browser TTS service.

The KArSL ONNX contract is `[1, 50, 736]` input and 502 output scores. Live recognition waits for the configured 1.47-second window (about 22 camera frames at 15 fps); the KArSL adapter then samples/interpolates extracted features to the model's 50 temporal steps. Each RGB frame is processed by
MediaPipe Tasks (pose, face, and one hand), then normalized into the model's 184-point x 4 feature
layout. The model's evaluation-time TSN bin-centre sampling with linear interpolation produces the
50-step sequence. The KArSL path bypasses the outer Holistic features, overlay, and generic clip
framing transform to preserve this input contract. The live graph advances its source window by 15
frames. A current-frame hand-presence gate stops predictions and clears temporal buffers immediately
when no hand is detected; inference resumes with a clean window when a hand reappears. The model returns its raw top
class and top-five class scores; it has no learned "no sign" output class, so a window with no hand
landmarks is returned as `NOT_DETECTED`.

The **KArSL Sign Tools** page searches full words before spelling unmatched Arabic words. It can select
clips from KArSL-502 and the class-folder videos under `data/videos` and
`data/raw/dataset - rebirth/dataset - rebirth`; identical copies are deduplicated and a matching
example is chosen randomly on each lookup. Arabic class names and filename transliterations are
searchable, alongside KArSL's English labels and aliases. Source clips are served as cached H.264/MP4
when necessary, and **Create one continuous video** combines selected clips into one seekable H.264/MP4
on the server. This is a local vocabulary lookup, not machine translation; unknown English text still
needs an Arabic translation. For camera
sign-to-text, select `karsl502` in the Recognition Platform model selector.

#### KArSL adapter fine-tuning

Run `python Sign-language-recognition/training/launch.py --model karsl502` and follow all three model-specific warnings. To
use a custom dataset, add `--data-dir "PATH"`; the default is `data/karsl502/training`. Arrange
videos as `<data-dir>/<model-id-or-label>/*.mp4`, with at least two distinct videos per class.
The exported KArSL bundle has one clip per class and is intentionally not accepted as a training
split. The training launcher does not duplicate clips or fabricate validation examples.

The original word-model training architecture and trainable checkpoint are not present in the
provided bundle. Fine-tuning therefore trains a regularized, class-specific affine adapter on the
frozen ONNX model's logits using Adam and cross-entropy, with validation split by video. The base
ONNX weights remain unchanged; this adapter can recalibrate existing classes but cannot learn new
signs or update the original ST-Transformer representation. The validation score is reported and
the previous adapter is backed up before replacement.

---

### Frontend ↔ Backend API Contract

| Direction | Transport | Endpoint | Purpose |
|---|---|---|---|
| Frontend → Backend | REST POST | `/api/sessions` | Create session, receive `session_id` |
| Frontend → Backend | REST GET | `/api/recognition/config?model_id=...` | Fetch window parameters for one model |
| Frontend → Backend | REST GET | `/api/models` | Fetch model list with `loaded`, `status`, `input_spec` |
| Frontend → Backend | REST POST | `/api/models/active` | Set active model filter |
| Frontend → Backend | REST POST | `/api/recognition/config/{session_id}` | Persist window changes for the supplied `model_id` |
| Frontend → Backend | WebSocket | `/api/recognition/ws/{session_id}` | Stream frames, receive predictions |
| Frontend → Backend | WS message | `{"type":"config","model_id":"...", ...}` | Live-update one model's window mid-stream |
| Frontend → Backend | WS message | `{"type":"reset"}` | Clear all session buffers |
| Backend → Frontend | WS message | `{status, label, confidence, model_id, ...}` | Prediction event |
| Frontend → Backend | REST POST | `/api/recognition/predict-video` | Batch video file inference |

---

## 1. Installation

### Backend Dependencies (Python 3.10+)

```powershell
pip install -r requirements.txt
```

Required packages:
- `fastapi` & `uvicorn`: API routing and WebSocket streaming
- `opencv-python`: Video decoding and frame handling
- `mediapipe`: Server-side hand-landmark extraction
- `pillow` & `numpy`: Image and tensor operations
- `tensorflow` & `huggingface-hub`: Required by the optional `arsl_katyy` model
- `pytest` & `httpx`: Automated testing

### Frontend Dependencies (Node.js 18+)

```powershell
cd Sign-language-recognition\frontend
npm install
npm run build
cd ..\..
```

---

## 2. Running the Platform

### Start the Backend

```powershell
python Sign-language-recognition\backend\main.py
```

Run this from the repository root. The launcher rebuilds the production frontend if any frontend
build input is newer than `Sign-language-recognition/frontend/dist`, then serves that bundle on `http://127.0.0.1:8000`.
It also clears a stale process holding port 8000 so an older UI is not left serving. Backend Python
changes require restarting the launcher.

### Start the Frontend (Development)

```powershell
cd Sign-language-recognition\frontend
npm run dev
```

Alternatively, `npm run build` compiles the production frontend into `Sign-language-recognition/frontend/dist`, which the FastAPI backend serves automatically at `http://localhost:8000`.

### Open the Application

Navigate to:
```
http://localhost:8000
```
(or `http://localhost:5173` if running Vite development server).

### Gemini API

The Gemini evaluator uses the stable `gemini-3.8-flash` GenerateContent model. Copy `.env.example` to `.env`, set `GEMINI_API_KEY` on the backend, then restart it:

```powershell
Copy-Item .env.example .env
# Edit .env and set GEMINI_API_KEY; do not put the key in frontend code.
```

The key is sent to Google in the server-side `x-goog-api-key` header and is never returned by the API or accepted from the frontend. `GEMINI_MODEL` can optionally override the default. Use **Test Key** in the frontend to check the live connection; quota and authentication errors are reported without replacing the original model prediction.

---

## 3. Using the Platform

### Live Camera Stream
1. Click **Start Camera** on the Live Camera tab.
2. The browser prompts for webcam permissions.
3. Frames are captured at 640×480 and streamed over WebSockets at ~15 fps.
4. Click **Stop Camera** at any time to release the webcam.

### Landmark Visualization
1. Click the **Landmark Overlay ON/OFF** button.
2. Full-body pose and hand landmarks are tracked and rendered in real time using client-side MediaPipe Tasks.
3. **Decoupled Architecture:** Client-side visualization is completely independent of server-side extraction. Disabling or enabling the overlay does not alter backend processing.

### Video File Upload
1. Switch to the **Video File Upload** tab.
2. Select or drag-and-drop a video file (`.mp4`, `.webm`, `.avi`, `.mov`).
3. Preview the video using the player.
4. Click **Run Recognition** to process the video through the configured model processing graph.

### Recognition Output
- When no models are configured or loaded, the platform displays: **No model yet trained.**
- When models are loaded and active, predictions appear in real-time, categorized into:
  - `DETECTED` (class label, confidence percentage, timestamp, model ID)
  - `NOT_DETECTED` (no sign identified above threshold)
  - `ERROR` (diagnostic inference error messages)

---

## 4. How to Add Your Model

Adding a new model requires **only two steps**:
1. Create a model class inheriting from `RecognitionModel`.
2. Register it in `Sign-language-recognition/backend/config/models.py`.

You **do not need to modify** any core backend or frontend files.

### Step 1: Create Your Model File

Create a directory in `models/`, for example `models/my_classifier/`:

```
models/
  my_classifier/
    model.py
    weights.pt (optional)
```

In `models/my_classifier/model.py`, implement `RecognitionModel`:

```python
from backend.models.interface import RecognitionModel, Prediction, PredictionStatus

class MySignClassifier(RecognitionModel):
    def __init__(self, config: dict):
        super().__init__(config)
        self.threshold = config.get("threshold", 0.7)

    @property
    def model_id(self) -> str:
        return "my_sign_classifier"

    def predict(self, model_input) -> Prediction:
        """
        model_input matches your configured input representation:
          - 'individual_frame': np.ndarray [H, W, 3]
          - 'video_window': List[np.ndarray]
          - 'landmark_window': List[LandmarkResult] or Dict with feature transforms
          - 'original_video': bytes
        """
        detected_label, confidence = self._my_inference(model_input)

        if confidence < self.threshold or detected_label is None:
            return Prediction.not_detected(model_id=self.model_id)

        return Prediction.detected(
            model_id=self.model_id,
            label=detected_label,
            confidence=confidence,
        )

    def _my_inference(self, data):
        return "hello", 0.94
```

### Step 2: Register in `Sign-language-recognition/backend/config/models.py`

```python
{
    "id": "my_sign_classifier",
    "name": "My Sign Classifier",
    "enabled": True,
    "path": "models/my_classifier",
    "entry_point": "model.py",
    "input": "landmark_window",
    "landmarks": ["hands"],
    "processing": [
        "frame_sampling",
        "landmark_extraction",
        "sliding_window",
    ],
    "window": {
        "size": 16,
        "stride": 4,
        "window_seconds": 1.07,
        "fps": 15,
        "jump_on_detection": False,
    },
    "config": {
        "threshold": 0.8,
    },
}
```

Restart the backend and the model is automatically loaded and executed.

---

## 5. Input Representations & Processing Graph Options

### Supported Input Types (`input`)
| Option | Description | Delivered Type |
|---|---|---|
| `"individual_frame"` | Single sampled RGB frame | `np.ndarray [H, W, 3]` |
| `"video_window"` | Rolling window of RGB frames | `List[np.ndarray]` (len=`size`) |
| `"frame_sequence"` | Complete sequence of decoded frames | `List[np.ndarray]` |
| `"landmark_window"` | Rolling window of landmark extractions | `List[LandmarkResult]` or feature `Dict` |
| `"landmark_sequence"` | Complete sequence of landmark extractions | `List[LandmarkResult]` |
| `"original_video"` | Raw encoded video file bytes | `bytes` |

### Supported Processing Nodes (`processing`)
- `"frame_sampling"`: Modulo downsampling — keeps every Nth frame (default interval=1).
- `"landmark_extraction"`: Runs MediaPipe Holistic; uses the shared precomputed result if available.
- `"sliding_window"`: Rolling temporal buffer parameterized by `window.size` and `window.stride`.
- `"feature_transform"`: Applies spatial/temporal normalizations to landmark sequences.

### Supported Feature Transformations (`features`)
- `"relative_to_wrist"`: Expresses all 21 3D points relative to landmark 0 (wrist origin).
- `"velocity"`: First-order frame-to-frame displacement $\Delta P(t) = P(t) - P(t-1)$.
- `"acceleration"`: Second-order acceleration $\Delta^2 P(t)$.
- `"magnitude"`: Euclidean norm for each coordinate.
- `"direction"`: Normalized unit displacement vectors.

---

## 6. Running Tests

```powershell
pytest
```

The automated test suite validates:
- Sliding window overlap and stride correctness
- Processing graph routing (frame, window, sequence, landmark)
- Session isolation across concurrent clients
- Prediction smoother provisional candidates, temporal consensus, and high-confidence fast-track
- REST and WebSocket API endpoints
- Spatial and temporal feature transformations
- Standardized Prediction format and error handling

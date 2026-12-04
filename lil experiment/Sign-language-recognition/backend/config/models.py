"""
Central model configuration file.

This is the primary place to register models and specify their processing requirements.
Each entry in MODELS describes an independent processing path for a model.

Schema:
  - id: (str) Unique model identifier.
  - name: (str) Display name.
  - enabled: (bool) Whether this model is active.
  - path: (str) Path to model directory (relative to project root).
  - entry_point: (str, optional) Entry Python file inside path (defaults to "model.py").
  - input: (str) Selected input representation delivered to the model.
      Options:
        - "original_video": Raw encoded video bytes.
        - "frame_sequence": List of all decoded RGB frames (list of np.ndarray).
        - "individual_frame": Single sampled RGB frame (np.ndarray [H, W, 3]).
        - "video_window": Sliding window of RGB frames (list of np.ndarray).
        - "landmark_sequence": List of extracted landmarks across all frames.
        - "landmark_window": Sliding window of extracted landmarks.
  - processing: (list of str) Optional processing nodes to activate.
      Supported nodes:
        - "frame_sampling": Modulo-based frame downsampling.
        - "landmark_extraction": MediaPipe hand landmark extraction.
        - "sliding_window": Accumulate items into rolling windows.
        - "feature_transform": Apply feature transformations to landmarks.
  - window: (dict, optional) Sliding window configuration.
      - "size": (int) Number of items per window (e.g. 12).
      - "stride": (int) Advance step between windows (e.g. 3).
  - continuous_input: (str, optional) Explicit alternative sequence representation
      supported when sliding-window processing is disabled for this model.
  - static_pose_recognition: (bool, optional) Allow this static-sign model to infer
      without movement; dynamic models remain motion-gated.
  - features: (list of str, optional) Feature transforms to apply when "feature_transform" node is enabled.
      Available transforms:
        - "relative_to_wrist": Coordinates relative to wrist landmark.
        - "velocity": First-order temporal difference ΔP(t).
        - "acceleration": Second-order temporal difference Δ²P(t).
        - "magnitude": Euclidean norm of coordinates.
  - not_detected: (any, optional) Value indicating non-detection (defaults to None).
  - config: (dict, optional) Model-specific hyperparameters or options passed to model constructor.
"""

MODELS = [
    {
        "id": "karsl502",
        "name": "KArSL-502 ST-Transformer (Arabic Signs)",
        "enabled": True,
        "path": "models/karsl502",
        "entry_point": "model.py",
        "input": "video_window",
        "continuous_input": "frame_sequence",
        "landmarks": [],
        "processing": ["sliding_window"],
        "min_window_frames": 2,
        "resample_short_windows": False,
        "window": {
            "window_seconds": 1.47,
            "displacement": 15,
            "stride": 15,
            "fps": 15,
            "jump_on_detection": False,
        },
        "overlay": False,
        "standardize_framing": False,
        "task": "text",
        "architecture": "ST-Transformer",
        "device": "cpu",
        "config": {"recognition_mode": "automatic"},
    },
    {
        "id": "arsl_transformer_sara",
        "name": "Arabic Sign Transformer — KArSL Alphabet (saraaedan)",
        "enabled": True,
        "path": "models/arsl_transformer_sara",
        "entry_point": "model.py",
        "input": "landmark_window",
        "landmarks": ["hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
            "sliding_window",
        ],
        "resample_short_windows": False,
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.5,
            "target_frames": 28,
        },
    },
    {
        "id": "bsl1k_i3d",
        "name": "BSL-1K / WLASL I3D Sign Recognizer",
        "enabled": True,
        "path": "models/bsl1k_i3d",
        "entry_point": "model.py",
        "input": "video_window",
        "landmarks": [],
        "processing": ["frame_sampling", "sliding_window"],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.15,
            "target_frames": 32,
        },
        "standardize_framing": True,
    },
    {
        "id": "s3d_wlasl",
        "name": "S3D Video Sign Recognizer",
        "enabled": True,
        "path": "models/s3d_wlasl",
        "entry_point": "model.py",
        "input": "video_window",
        "landmarks": [],
        "processing": ["frame_sampling", "sliding_window"],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.15,
            "min_frames": 16,
            "target_frames": 32,
            "spatial_size": [224, 224],
        },
        "standardize_framing": True,
    },
    {
        "id": "arsl_katyy",
        "name": "Arabic Sign Language — Letters & Numbers (katyy2000)",
        "enabled": True,
        "path": "models/arsl_katyy",
        "entry_point": "model.py",
        "input": "individual_frame",
        "static_pose_recognition": True,
        "landmarks": ["hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
        ],
        "config": {
            "threshold": 0.6,
        },
    },
    {
        "id": "arsl_rf_tasneem",
        "name": "Arabic Sign Language Random Forest (Tasneem Dweiri)",
        "enabled": True,
        "path": "models/arsl_rf_tasneem",
        "entry_point": "model.py",
        "input": "individual_frame",
        "static_pose_recognition": True,
        "landmarks": ["hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
        ],
        "config": {
            "threshold": 0.40,
        },
    },
    {
        "id": "asl_svm_hnam",
        "name": "ASL Alphabet & Digits SVM (hnam25 - 90.5% Acc)",
        "enabled": True,
        "path": "models/asl_svm_hnam",
        "entry_point": "model.py",
        "input": "individual_frame",
        "static_pose_recognition": True,
        "landmarks": ["hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
        ],
        "config": {
            "threshold": 0.35,
        },
    },
    {
        "id": "arsl_ishara_lstm",
        "name": "Ishara Dhad — Arabic Word-Level Sign LSTM (20 Signs)",
        "enabled": True,
        "path": "models/arsl_ishara_lstm",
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
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.40,
            "target_frames": 30,
        },
    },
    {
        "id": "wlasl_i3d",
        "name": "WLASL I3D Sign Recognizer (Egyptian Sign Language)",
        "enabled": True,
        "path": "models/wlasl_i3d",
        "entry_point": "model.py",
        "input": "video_window",
        "landmarks": [],
        "processing": ["frame_sampling", "sliding_window"],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.20,
            "target_frames": 32,
        },
        "standardize_framing": True,
    },
    {
        "id": "wlasl_tgcn",
        "name": "WLASL TGCN Skeleton Sign Recognizer (Egyptian Sign Language)",
        "enabled": True,
        "path": "models/wlasl_tgcn",
        "entry_point": "model.py",
        "input": "landmark_window",
        "landmarks": ["pose", "hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
            "sliding_window",
        ],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.40,
            "target_frames": 25,
        },
    },
    {
        "id": "custom_esl_classifier",
        "name": "Custom ESL Classifier (SVM / RF / MLP)",
        "enabled": True,
        "path": "models/custom_esl_classifier",
        "entry_point": "model.py",
        "input": "landmark_window",
        "continuous_input": "landmark_sequence",
        "landmarks": ["hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
            "sliding_window",
        ],
        "resample_short_windows": False,
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.05,
        },
    },
    {
        "id": "custom_esl_lstm",
        "name": "Custom ESL BiLSTM + Attention",
        "enabled": True,
        "path": "models/custom_esl_lstm",
        "entry_point": "model.py",
        "input": "landmark_window",
        "landmarks": ["hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
            "sliding_window",
        ],
        "resample_short_windows": False,
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.05,
        },
    },
    {
        "id": "openhands_stgcn",
        "name": "OpenHands Decoupled ST-GCN (67-Node Pose+Hands)",
        "enabled": True,
        "path": "models/openhands_stgcn",
        "entry_point": "model.py",
        "input": "landmark_window",
        "landmarks": ["pose", "hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
            "sliding_window",
        ],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.05,
            "target_frames": 75,
        },
    },
    {
        "id": "signvlm",
        "name": "SignVLM (CLIP ViT-B/16 + Temporal EVL Decoder)",
        "enabled": True,
        "path": "models/signvlm",
        "entry_point": "model.py",
        "input": "video_window",
        "landmarks": [],
        "processing": ["frame_sampling", "sliding_window"],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.15,
            "target_frames": 16,
            "spatial_size": 224,
        },
        "standardize_framing": True,
    },
    {
        "id": "phonssm",
        "name": "PhonSSM (Anatomical GAT + Phonological BiSSM + HPC)",
        "enabled": True,
        "path": "models/phonssm",
        "entry_point": "model.py",
        "input": "landmark_window",
        "landmarks": ["pose", "hands"],
        "processing": [
            "frame_sampling",
            "landmark_extraction",
            "sliding_window",
        ],
        "window": {
            "size": 16,
            "displacement": 4,
            "stride": 4,
            "window_seconds": 2.4,
            "fps": 15,
            "jump_on_detection": False,
        },
        "config": {
            "threshold": 0.25,
            "target_frames": 30,
        },
    },
]
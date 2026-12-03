Egyptian Sign Language Recognition Platform
This repository contains an experimental platform for Egyptian Sign Language (ESL) recognition, along with model prototypes and project documentation.

The platform is designed to try multiple recognition models and study how they behave under different conditions and configurations. It provides a configurable temporal sliding window, so a model that normally classifies a single frame or video clip can be used as part of a continuous recognition pipeline. The platform also supports experimenting with window settings, prediction algorithms, and other features that affect recognition over time.

It does not automatically convert every classifier into a continuous recognizer: each model still needs a compatible adapter and input configuration. The shared pipeline provides the streaming, windowing, and prediction-handling components around it.

What the platform does
The active application combines a FastAPI backend and a React frontend. It supports:

Live and uploaded-video recognition: Send camera frames over a WebSocket or process a video file.
Multiple model integrations: Register models with their own input formats and processing configuration. More than one model can be activated; inference runs sequentially, with separate processing state for each model.
Configurable temporal windows: Set window size or duration, stride/displacement, and FPS for each model. The stride controls how much consecutive windows overlap.
Continuous prediction handling: Apply temporal smoothing and confirmation strategies to stabilize model predictions across windows.
Landmark processing: Use MediaPipe landmarks, with optional smoothing and sequence controls.
Training and evaluation tools: Collect labeled video samples and use the platform’s evaluation and training workflows.
KArSL sign tools: Use the integrated KArSL-related recognition and sign-video features.
A typical live pipeline is:

Text
Camera frames
    → frame decoding
    → optional landmark extraction
    → each active model's own window and processing graph
    → model inference
    → prediction smoothing
    → recognition results
Each model has its own window buffer and prediction state for each browser session. This lets you adjust one model’s configuration without silently changing another’s.

Experimenting with models
Model registrations and their processing settings are configured in:

Text
Sign-language-recognition/backend/config/models.py
A model’s configuration describes how it receives data, which processing steps it uses, and its window settings. Depending on the model, inputs may be individual frames, frame sequences, video windows, landmark windows, or original video bytes.

For a useful comparison, run models on the same videos or camera conditions and record the configuration used for each run. Consider varying one setting at a time—such as window duration, stride, FPS, or prediction confirmation method—to understand how it affects continuous output. The platform supplies tools and configuration points for these experiments; conclusions still depend on the data and evaluation method used.

Repository layout
Path	Contents
Sign-language-recognition/	The active recognition platform. Contains the FastAPI backend, React frontend, and model-training code.
sign/language/recognition/	Recognition-platform documentation and support files: the detailed README, Python requirements, and models link reference.
Model/	Standalone experiments, previous implementations, and supporting model assets. See the folder breakdown below.
docs/	Project proposal, milestone presentation, phase-one documentation, and research material.
Active platform folders
Path	Contents
Sign-language-recognition/backend/	FastAPI application and server-side recognition pipeline.
Sign-language-recognition/backend/api/	REST and WebSocket routes for recognition, models, sessions, evaluation, learning, and sign-video tools.
Sign-language-recognition/backend/config/	Model registrations and application storage configuration.
Sign-language-recognition/backend/processing/	Sliding windows, frame and landmark processing, sequence handling, and prediction smoothing.
Sign-language-recognition/backend/registry/	Model interfaces, discovery, and loading.
Sign-language-recognition/backend/sessions/	Per-session state management.
Sign-language-recognition/backend/evaluation/, learning/, media/, and services/	Supporting evaluation, learning, media, and service functionality.
Sign-language-recognition/frontend/	React, TypeScript, and Vite application. src/ contains the main UI, pages, components, and browser services; public/ contains static assets.
Sign-language-recognition/training/	Training launcher and training code. core/ holds shared data and preprocessing utilities, per_model/ holds model-specific training implementations, and scripts/ contains training and analysis scripts.
Model/ contents
Model/ contains earlier or separate experiments; it is not the active application entry point.

Path	Contents
Model/(text & voice)-to-sign/	A browser-based text/voice-to-sign project, including its dictionary data, sign assets, and web files.
Model/Sign To Audio/	Sign/audio-related prototype assets, including a video folder and gallery.
Model/Sign-language-recognition-amr/	An earlier standalone recognition-platform copy, with its own backend, frontend, training material, and WLASL-related content.
Model/StT,TtS/	Speech-to-text and text-to-speech browser modules and their supporting web files.
Model/Prompt.md	Project prompt/reference material.
docs/ contents
The docs/ folder holds project and research documents:

Proposal.pdf — project proposal
Project MileStone 1.pptx — milestone presentation
Project Documentation Phase1.pdf — phase-one project documentation
Rafeeq LLM Track Research.pdf — LLM-track research material
Getting started
Run these commands from the repository root:

bash
python -m pip install -r sign/language/recognition/requirements.txt

cd Sign-language-recognition/frontend
npm install
npm run build
cd ../..

python Sign-language-recognition/backend/main.py
Then open http://localhost:8000. To run the frontend in development mode, run npm run dev from Sign-language-recognition/frontend.

For detailed architecture, model configuration, training, and usage instructions, see sign/language/recognition/README.md.


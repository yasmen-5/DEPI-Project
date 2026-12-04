# 🤖 Sign Language & AI Projects

### Machine Learning • Sign Language Recognition • Deep Learning • API Integrations

A collection of sign-language-related projects, machine learning experiments, recognition models, and application prototypes.

This repository brings together several independent projects that explore different approaches to sign language technology, including sign recognition, text and voice-to-sign conversion, sign-to-audio systems, and API-based integrations.

Rather than treating everything as one application, the repository preserves these projects as separate implementations while providing a shared place to explore, develop, test, and improve them.

---

## 📌 Repository Overview

The repository consists of two main categories:

**1. Recognition Experimentation Platform**

An independent platform designed to simplify the integration, testing, and comparison of multiple machine learning and deep learning models. It provides a configurable environment for experimenting with different architectures, input formats, preprocessing pipelines, and temporal prediction strategies.

**2. Independent Projects & Model Implementations**

A collection of additional projects, models, and prototypes covering different aspects of sign language technology. These projects have their own implementations and purposes and are not necessarily dependent on the recognition platform.

Our goal is to continue improving these implementations, exploring better models, and developing more effective ways to connect recognition systems with practical applications.

---

## 🧩 Project Architecture

The repository is organized around independent projects rather than a single application.

```mermaid
flowchart TD
    A["Sign Language & AI Projects"] --> B["Recognition Testing Platform"]
    A --> C["Independent Projects & Models"]
    A --> D["Documentation & Research"]

    B --> E["Model Integration"]
    B --> F["Live & Video Testing"]
    B --> G["Temporal Processing"]
    B --> H["Model Comparison"]

    C --> I["Text & Voice to Sign"]
    C --> J["Sign to Audio"]
    C --> K["Speech-to-Text & Text-to-Speech"]
    C --> L["Recognition Models"]
    C --> M["API Integrations"]

    D --> N["Project Documentation"]
    D --> O["Research & Presentations"]
```

Each component can be developed and improved independently. The recognition platform provides an experimental environment for testing compatible models, but it does not serve as the application framework for every project in the repository.

---

# 🔬 1. Sign Language Recognition Testing Platform

**Location:** `Sign-language-recognition/`

The Egyptian Sign Language Recognition Platform is an experimental environment developed to make working with different machine learning and deep learning recognition algorithms easier.

Its main purpose is to provide a unified, configurable, and interactive interface for integrating, testing, and experimenting with multiple independent recognition models.

Instead of building a separate application for every model, the platform provides shared infrastructure that allows different algorithms to be integrated through their own adapters and configurations.

### 🎯 Why We Built It

Working with different recognition models introduces several challenges:

- Models have different architectures and dependencies.
- Their expected inputs may vary significantly.
- Some work with individual images, while others require video sequences or landmarks.
- Preprocessing and inference requirements differ between implementations.
- Comparing models through separate applications makes experimentation unnecessarily complicated.
- Models designed for isolated sign classification do not automatically support continuous recognition.

We developed this platform to simplify those challenges.

It allows us to experiment with different recognition approaches through one interface while keeping the underlying model implementations independent.

### ⚙️ Main Features

| Feature | Description |
|---|---|
| Multiple Model Integration | Register and test multiple independent recognition algorithms. |
| Flexible Input Support | Accommodate image frames, video clips, frame sequences, landmarks, and other model-specific inputs. |
| Model-Specific Configuration | Configure preprocessing, input handling, and inference settings independently. |
| Live Recognition | Test compatible models using real-time camera input through WebSockets. |
| Video Recognition | Upload and process pre-recorded videos. |
| Temporal Sliding Windows | Experiment with different window sizes, durations, and strides. |
| Prediction Processing | Apply temporal smoothing and prediction confirmation strategies. |
| Landmark Processing | Integrate MediaPipe-based landmark extraction and processing. |
| Model Training | Access training and data collection workflows. |
| Evaluation | Experiment with different configurations and evaluate model behavior. |
| Interactive Interface | Manage and interact with different recognition models through a shared frontend. |

### 🏗️ How the Platform Works

The platform separates model-specific functionality from shared application infrastructure.

Each model can have its own adapter, input requirements, preprocessing operations, and temporal configuration.

A simplified representation:

```mermaid
flowchart TD
    A["Camera / Uploaded Video"] --> B["Frame Processing"]
    B --> C["Optional Landmark Extraction"]

    C --> D["Model Registry"]

    D --> E["Model A Adapter"]
    D --> F["Model B Adapter"]
    D --> G["Model C Adapter"]

    E --> H["Model A Inference"]
    F --> I["Model B Inference"]
    G --> J["Model C Inference"]

    H --> K["Prediction Processing"]
    I --> K
    J --> K

    K --> L["Smoothing & Confirmation"]
    L --> M["Recognition Results"]
```

The platform supports different models without forcing them to share the same internal architecture or input representation.

Multiple models can be activated simultaneously. In the current implementation, inference is performed sequentially, with separate processing buffers and prediction states for each model and browser session.

### 🧠 Experimenting With Continuous Recognition

One of the most important reasons for developing this platform was to investigate the transition from isolated sign classification to continuous sign recognition.

Many existing classifiers expect a complete image or video clip containing an individual sign.

Continuous recognition is more complicated because the system must process uninterrupted signing, identify meaningful temporal segments, and distinguish consecutive signs.

The platform provides a configurable sliding-window mechanism to experiment with this problem.

For example:

```text
Continuous Video Stream
──────────────────────────────────────────────>

Window 1: [ F1 F2 F3 F4 F5 F6 ]
Window 2:       [ F3 F4 F5 F6 F7 F8 ]
Window 3:             [ F5 F6 F7 F8 F9 F10 ]
Window 4:                   [ F7 F8 F9 F10 F11 F12 ]
```

The main configurable parameters include:

- **Window Size:** Number of frames or duration processed together.
- **Stride:** Displacement between consecutive windows.
- **FPS:** Temporal sampling rate.
- **Prediction Smoothing:** Reduces unstable predictions across consecutive windows.
- **Confirmation Strategies:** Determines when a prediction should be accepted.

However, sliding windows alone do not transform every classifier into a continuous recognizer. Each model still requires a compatible adapter and suitable input configuration.

### 🚀 Our Future Direction

The platform is a testing and experimentation environment, and its current implementation is only an intermediate stage of our work.

We aim to investigate:

1. **Better Temporal Windows:** Finding optimal window durations and strides for different recognition models.
2. **Adaptive Windowing:** Exploring windows that adapt to the duration and movement characteristics of individual signs.
3. **Automatic Sign Segmentation:** Developing methods to identify sign beginnings and endings without relying entirely on manually segmented videos.
4. **Continuous Prediction:** Investigating techniques that combine isolated classifiers with temporal processing to support uninterrupted signing.
5. **Improved Model Integration:** Making it easier to integrate different architectures and input formats.
6. **Better Recognition Models:** Experimenting with new architectures, improved preprocessing, and more suitable training data.
7. **Performance Optimization:** Reducing inference latency while maintaining prediction stability.

Our broader research objective is to investigate a reusable approach that can help adapt isolated sign classifiers into more effective continuous predictors, without requiring every model to be redesigned from scratch.

This remains an ongoing research challenge, not a fully solved feature.

---

# 🧠 2. Independent Models & Projects

**Location:** `Model/`

This directory contains additional implementations, model experiments, and standalone projects.

These projects are independent of the recognition testing platform and may have their own application structures, dependencies, and execution requirements.

They represent different approaches to sign language technology and related communication systems.

| Project | Description |
|---|---|
| `(text & voice)-to-sign/` | Browser-based text and voice-to-sign project, including dictionary data and sign assets. |
| `Sign To Audio/` | Sign/audio-related prototype and supporting video and gallery assets. |
| `Sign-language-recognition-amr/` | An earlier standalone recognition implementation with its own backend, frontend, and training material. |
| `StT,TtS/` | Speech-to-text and text-to-speech browser modules. |
| `Prompt.md` | Project prompt and reference material. |

### Our Direction

We aim to continue improving these projects by:

- Exploring more capable machine learning architectures.
- Improving existing models and their training pipelines.
- Investigating better datasets and preprocessing techniques.
- Improving communication between different system components.
- Exploring additional API integrations.
- Making the prototypes more reliable and practical.

These projects are at different stages of development, and their future improvements will depend on their individual requirements.

---

# 🔗 3. API Integrations & Application Development

In addition to recognition and model experimentation, the repository includes work exploring how sign-language-related systems can connect with external applications and communication services.

This includes API-based integration concepts, such as connecting applications with WhatsApp through its API.

The objective is to explore ways to make these technologies more accessible and useful beyond standalone recognition demonstrations.

Potential development directions include:

- Connecting recognition systems with external applications.
- Exploring WhatsApp API-based communication workflows.
- Integrating speech and text processing.
- Improving interactions between recognition models and application interfaces.
- Developing more practical communication workflows.

These integrations are separate development efforts and are not inherently part of the recognition testing platform.

---

# 📁 4. Repository Structure

```text
Repository/
│
├── Sign-language-recognition/
│   │
│   ├── backend/
│   │   ├── api/
│   │   ├── config/
│   │   ├── processing/
│   │   ├── registry/
│   │   ├── sessions/
│   │   ├── evaluation/
│   │   ├── learning/
│   │   ├── media/
│   │   └── services/
│   │
│   ├── frontend/
│   │   ├── src/
│   │   └── public/
│   │
│   └── training/
│       ├── core/
│       ├── per_model/
│       └── scripts/
│
├── Model/
│   ├── (text & voice)-to-sign/
│   ├── Sign To Audio/
│   ├── Sign-language-recognition-amr/
│   ├── StT,TtS/
│   └── Prompt.md
│
├── sign/
│   └── language/
│       └── recognition/
│           ├── README.md
│           └── requirements.txt
│
└── docs/
    ├── Proposal.pdf
    ├── Project MileStone 1.pptx
    ├── Project Documentation Phase1.pdf
    └── Rafeeq LLM Track Research.pdf
```

### Directory Responsibilities

| Directory | Purpose |
|---|---|
| `Sign-language-recognition/` | Active experimental platform for integrating, testing, and comparing recognition models. |
| `Model/` | Independent projects, model implementations, and supporting assets. |
| `sign/language/recognition/` | Recognition platform documentation and dependencies. |
| `docs/` | Project proposals, presentations, documentation, and research material. |

---

# 🛠️ 5. Technology Stack

The technologies used vary between individual projects.

The main recognition testing platform uses:

| Component | Technologies |
|---|---|
| Backend | Python, FastAPI |
| Frontend | React, TypeScript, Vite |
| Machine Learning | Scikit-learn, TensorFlow, PyTorch |
| Computer Vision | OpenCV, MediaPipe |
| Model Interchange | ONNX |
| Communication | REST APIs, WebSockets |
| Data Processing | NumPy, Pandas |

Individual models and independent projects may require additional libraries and dependencies.

---

# 🚀 6. Getting Started

The following instructions apply specifically to the **recognition testing platform**, not every project in the repository.

### Prerequisites

- Python
- Node.js and npm
- Required model weights and assets for the selected models
- Compatible dependencies for the selected recognition algorithms

### Installation

Run the commands from the repository root.

**1. Install Python dependencies**

```bash
python -m pip install -r sign/language/recognition/requirements.txt
```

**2. Install frontend dependencies**

```bash
cd Sign-language-recognition/frontend
npm install
```

**3. Build the frontend**

```bash
npm run build
```

**4. Return to the repository root**

```bash
cd ../..
```

**5. Start the backend**

```bash
python Sign-language-recognition/backend/main.py
```

Open the application:

```text
http://localhost:8000
```

### Frontend Development Mode

To run the frontend independently during development:

```bash
cd Sign-language-recognition/frontend
npm run dev
```

For detailed setup instructions, model configuration, and platform architecture, see:

[Recognition Platform Documentation](sign/language/recognition/README.md)

> **Note:** The instructions above only cover the recognition platform. Other projects have their own setup procedures and dependencies.

---

# 📚 7. Documentation & Research

The `docs/` directory contains supporting project documentation and research material.

| File | Description |
|---|---|
| `Proposal.pdf` | Original project proposal. |
| `Project MileStone 1.pptx` | Project milestone presentation. |
| `Project Documentation Phase1.pdf` | Phase-one project documentation. |
| `Rafeeq LLM Track Research.pdf` | LLM-track research material. |

For detailed recognition-platform instructions, consult:

[`sign/language/recognition/README.md`](Sign-language-recognition/README.md)

---

# 🔭 8. Current Status & Future Development

This repository represents an ongoing collection of projects and experiments.

The recognition platform provides an environment for integrating and testing multiple independent models, while the other directories preserve separate implementations and application prototypes.

Our work is not limited to maintaining the current implementations. We intend to continue exploring improvements across the different projects.

**Our main development priorities include:**

- Improving the accuracy and generalization of recognition models.
- Exploring additional machine learning and deep learning architectures.
- Developing better temporal processing and segmentation techniques.
- Investigating methods for converting isolated sign classifiers into continuous predictors.
- Optimizing recognition latency and computational requirements.
- Improving existing sign-language-related applications.
- Exploring practical API integrations and communication workflows.

The current repository should be understood as a snapshot of our ongoing development process. Its implementations, architectures, and capabilities will continue to evolve as we experiment, evaluate results, and develop better approaches.

---

<p align="center">
  <b>Exploring. Experimenting. Improving.</b>
  <br>
  Building better approaches to sign language technology through machine learning and software development.
</p>

# DEPI Project: Two-Way Sign Language Translation

> One-line summary: [e.g. "A two-way translator that converts sign language to text/voice and speech/text back to sign language"]

Built as part of the **Digital Egypt Pioneers Initiative (DEPI)**.

---

## Overview

[2-3 sentences: the communication gap between Deaf/hard-of-hearing and hearing people, and how this project bridges it in both directions.]

## How It Works

```
Sign language video  ──►  Sign-to-Text-Voice  ──►  Text + Voice

Speech / Text        ──►  Speech-Text-Modules ──►  Text
Text / Voice         ──►  Text-Voice-to-Sign  ──►  Sign language output
```

## Modules

All modules live in the `Models/` folder.

| Module | Folder | What it does |
|---|---|---|
| Sign → Text/Voice | `Models/Sign-to-Text-Voice` | Recognizes signs from video and outputs text and spoken audio |
| Speech ↔ Text | `Models/Speech-Text-Modules` | Speech-to-text and text-to-speech components used by the pipeline |
| Text/Voice → Sign | `Models/Text-Voice-to-Sign` | Converts text or speech into sign language output |

`Models/Prompt.md` contains [the prompt(s) used, describe briefly].

## Tech Stack

- Python
- [PyTorch / TensorFlow]
- [MediaPipe / OpenCV]
- [Speech libraries, e.g. Whisper, gTTS]

## Getting Started

```bash
# 1. Clone the repo
git clone https://github.com/yasmen-5/DEPI-Project.git
cd DEPI-Project/Models

# 2. Create an environment (recommended)
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt  # [add this file if missing]
```

### Run a module

```bash
cd Sign-to-Text-Voice
python [main_file].py
```

(Repeat for `Speech-Text-Modules` and `Text-Voice-to-Sign`.)

## Results

[Accuracy / WER / demo screenshots or GIFs per module.]

## Project Structure

```
DEPI-Project/
├── Deliverables/
├── Models/
│   ├── Sign-to-Text-Voice/
│   ├── Speech-Text-Modules/
│   ├── Text-Voice-to-Sign/
│   └── Prompt.md
└── docs/
```

## Team

| Name | Role | GitHub |
|---|---|---|
| Yasmen | [role] | [@yasmen-5](https://github.com/yasmen-5) |
| Ismail | [role] | [@Ismail10011](https://github.com/Ismail10011) |

## Acknowledgements

- Digital Egypt Pioneers Initiative (DEPI)
- [Datasets / pretrained models used]

## License

[MIT / none yet]

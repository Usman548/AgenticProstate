# AgenticProstate

**An LLM-Guided Scientific Imaging Workflow for Prostate MRI Segmentation**

AgenticProstate is an agentic deep learning pipeline that orchestrates prostate zone segmentation on the [Medical Segmentation Decathlon Task05 Prostate](https://decathlon-10.grand-challenge.org/) dataset. An LLM-based coordinator (or rule-based fallback) plans and executes imaging tools — data inspection, training, evaluation, inference, and reporting — while a 3D U-Net performs voxel-wise segmentation of the peripheral zone (PZ) and transitional zone (TZ).

---

## Features

- **Agentic workflow** — LLM-guided tool orchestration with automatic fallback when no API key is set
- **3D U-Net segmentation** — Dual-channel T2 + ADC MRI input via [MONAI](https://monai.io/)
- **End-to-end pipeline** — Inspect → Train → Evaluate → Predict → Report
- **Reproducible outputs** — Checkpoints, JSON metrics, NIfTI predictions, and markdown reports
- **Modular design** — Separate modules for data, model, training, evaluation, tools, and agent coordination

---

## Architecture

```mermaid
flowchart TB
    User[User / CLI Query] --> Agent[Agent Coordinator]
    Agent --> T1[inspect_dataset]
    Agent --> T2[run_training]
    Agent --> T3[run_evaluation]
    Agent --> T4[run_test_inference]
    Agent --> T5[generate_report]
    T2 --> Model[3D U-Net]
    Model --> Checkpoint[checkpoints/]
    T3 --> Metrics[Dice Score]
    T4 --> Predictions[outputs/predictions/]
    T5 --> Report[outputs/workflow_report.md]
```

| Layer | Role |
|-------|------|
| **Agent Coordinator** | Parses intent, sequences tools, aggregates results |
| **Tools** | Callable functions for each pipeline stage |
| **3D U-Net** | Segmentation model (background, PZ, TZ) |
| **Task05_Prostate** | T2 + ADC MRI volumes and zone masks |

---

## Dataset

This project uses **Task05_Prostate** from the Medical Segmentation Decathlon (MSD).

| Property | Value |
|----------|-------|
| Task | Prostate transitional zone (TZ) and peripheral zone (PZ) segmentation |
| Modalities | T2-weighted MRI, ADC map |
| Training cases | 32 |
| Test cases | 16 |
| Labels | `0` = background, `1` = PZ, `2` = TZ |
| License | CC-BY-SA 4.0 |

### Expected directory layout

Place the dataset under `Task05_Prostate/` in the project root:

```
Task05_Prostate/
├── Train_images/          # 32 dual-channel MRI volumes (.nii)
├── Train_masks/           # 32 segmentation masks (.nii)
├── Test_images/           # 16 test MRI volumes (.nii)
└── dataset.json           # MSD metadata
```

> **Note:** MRI volumes are not included in this repository due to size. Download Task05 from the [MSD website](http://medicaldecathlon.com/) and organize files as shown above.

---

## Project Structure

```
.
├── agenticprostate/
│   ├── agent/
│   │   └── coordinator.py       # LLM / rule-based workflow orchestrator
│   ├── tools/
│   │   └── prostate_tools.py    # Agent-callable pipeline tools
│   ├── config.py                # Paths and hyperparameters
│   ├── dataset.py               # Data loading and preprocessing
│   ├── model.py                 # 3D U-Net definition
│   ├── train.py                 # Training loop
│   ├── evaluate.py              # Validation and test inference
│   └── metrics.py               # Dice score computation
├── Task05_Prostate/             # Dataset (not tracked — see .gitignore)
├── checkpoints/                 # Saved model weights (generated)
├── outputs/                     # Reports and predictions (generated)
├── main.py                      # CLI entry point
├── requirements.txt
└── README.md
```

---

## Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (optional, recommended for training)

### Setup

```bash
git clone https://github.com/usman548/AgenticProstate.git
cd AgenticProstate

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

Download and place the Task05 Prostate dataset in `Task05_Prostate/` before running the pipeline.

---

## Usage

### Full pipeline

Runs all steps: inspect → train → evaluate → predict → report.

```bash
python main.py --mode full --epochs 50
```

### Individual modes

| Mode | Command | Description |
|------|---------|-------------|
| Inspect | `python main.py --mode inspect` | Print dataset statistics |
| Train | `python main.py --mode train --epochs 50` | Train the 3D U-Net |
| Evaluate | `python main.py --mode evaluate` | Compute Dice on validation set |
| Predict | `python main.py --mode predict` | Segment test cases |
| Report | `python main.py --mode report` | Generate markdown summary |
| Agent | `python main.py --mode agent --query "..."` | LLM-guided workflow |

### LLM-guided mode

Set an OpenAI API key to enable natural-language orchestration:

```bash
# Windows PowerShell
$env:OPENAI_API_KEY = "your-api-key"
$env:AGENTICPROSTATE_LLM_MODEL = "gpt-4o-mini"   # optional

python main.py --mode agent --query "Inspect the dataset, train for 50 epochs, and generate a report"
```

Without an API key, the agent falls back to keyword-based routing (`inspect`, `train`, `evaluate`, `predict`, `report`, `full`).

---

## Configuration

Default settings are defined in `agenticprostate/config.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `spatial_size` | `(128, 128, 16)` | Resampled volume dimensions |
| `in_channels` | `2` | T2 + ADC |
| `num_classes` | `3` | Background, PZ, TZ |
| `batch_size` | `2` | Training batch size |
| `num_epochs` | `50` | Training epochs |
| `learning_rate` | `1e-4` | AdamW learning rate |
| `val_ratio` | `0.2` | Validation split ratio |

---

## Outputs

After running the pipeline:

| Path | Description |
|------|-------------|
| `checkpoints/best_prostate_unet.pt` | Best model checkpoint (by validation Dice) |
| `outputs/training_history.json` | Per-epoch loss and Dice |
| `outputs/evaluation_report.json` | Per-case and per-class Dice scores |
| `outputs/test_predictions.json` | Paths to predicted test masks |
| `outputs/predictions/*.nii.gz` | Predicted segmentation masks |
| `outputs/workflow_report.md` | Human-readable workflow summary |

---

## Model

- **Architecture:** 3D U-Net ([MONAI](https://docs.monai.io/en/stable/networks.html#unet))
- **Input:** Dual-channel volume — T2 and ADC — shape `(2, 128, 128, 16)`
- **Output:** 3-class voxel-wise logits — background, PZ, TZ
- **Loss:** Dice + Cross-Entropy (`DiceCELoss`)
- **Metric:** Mean Dice score (foreground classes PZ and TZ)

---

## Dependencies

```
torch>=2.0.0
monai>=1.3.0
nibabel>=5.0.0
numpy>=1.24.0
openai>=1.0.0        # optional — LLM agent mode only
```

---

## Acknowledgments

- **Dataset:** [Medical Segmentation Decathlon — Task05 Prostate](http://medicaldecathlon.com/)  
  Radboud University, Nijmegen Medical Centre. License: CC-BY-SA 4.0.
- **Frameworks:** [PyTorch](https://pytorch.org/), [MONAI](https://monai.io/)

---

## License

This codebase is provided for research and educational use. The Task05 Prostate dataset is subject to its own [CC-BY-SA 4.0 license](https://creativecommons.org/licenses/by-sa/4.0/). Add your preferred license for the code before publishing.

---

## Citation

If you use this project, please cite the MSD dataset:

```bibtex
@article{simpson2019large,
  title={A large annotated medical image dataset for the development and evaluation of segmentation algorithms},
  author={Simpson, Amber L and Antonelli, Michela and Spadaro, Spadaro and others},
  journal={arXiv preprint arXiv:1902.09063},
  year={2019}
}
```

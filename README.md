# GenAI Assignment 05 — Qwen2-VL QLoRA for Document-to-Markdown

This project fine-tunes **Qwen2-VL-2B-Instruct** using **QLoRA (4-bit quantization)** to convert document images into structured Markdown.

The notebook is designed to run efficiently on **Kaggle dual T4 GPUs** while remaining memory-safe and reproducible.

---

# Project Overview

In this project, we:

* Explored the Nougat-style document dataset.
* Matched document images with corresponding Markdown files.
* Built ChatML-style multimodal training samples.
* Split the dataset into **80% training** and **20% validation**.
* Fine-tuned `Qwen/Qwen2-VL-2B-Instruct` using:

  * QLoRA
  * 4-bit quantization
  * PEFT LoRA adapters
* Generated Markdown predictions from validation images.
* Compared predictions with ground truth Markdown.
* Visualized predictions for:

  * Training samples
  * Unseen validation samples
* Evaluated results using text similarity metrics.

---

# Model Used

We use:

* **Base Model:** `Qwen/Qwen2-VL-2B-Instruct`
* **Technique:** QLoRA Fine-Tuning
* **Quantization:** 4-bit NF4
* **Frameworks:**

  * Transformers
  * PEFT
  * BitsAndBytes
  * Accelerate
  * Datasets

---

# Dataset

The project expects a dataset containing:

* Document page images (`.png`, `.jpg`, etc.)
* Corresponding Markdown/Text files (`.md`, `.txt`, etc.)

The notebook automatically:

* Recursively scans folders
* Matches image/markdown pairs using filename stems
* Performs dataset exploration
* Handles train-validation splitting

---

# Repository Structure

```bash
.
├── genai-a5.ipynb
├── README.md
└── outputs/
    ├── trained adapters
    ├── generated markdown
    └── evaluation results
```

---

# Features

## Dataset Exploration

* Visual inspection of document images
* Markdown length analysis
* Image resolution analysis
* Dataset statistics

## Memory-Safe Training

Optimized for Kaggle T4 GPUs:

* Gradient checkpointing
* 4-bit quantization
* LoRA adapters
* Mixed precision training
* Conservative batch sizing

## Markdown Generation

The model generates:

* Headings
* Tables
* Lists
* Paragraphs
* Structured document formatting

## Evaluation

Includes:

* Validation predictions
* Ground truth comparisons
* Text similarity metrics
* Visualization of generated Markdown

---

# How to Run on Kaggle

## Step 1 — Create a Kaggle Notebook

Go to:

* [https://www.kaggle.com/code](https://www.kaggle.com/code)

Create a new notebook.

---

## Step 2 — Enable GPU

In Kaggle notebook settings:

* Accelerator → **GPU**
* GPU Type → **T4 x2** (recommended)

---

## Step 3 — Upload the Notebook

Upload:

```bash
genai-a5.ipynb
```

You can drag and drop the notebook directly into Kaggle.

---

## Step 4 — Add Dataset

Upload or attach your dataset containing:

```bash
images/
markdown/
```

Example:

```bash
dataset/
├── page1.png
├── page1.md
├── page2.png
├── page2.md
```

---

## Step 5 — Install Dependencies

Run the first installation cell:

```python
!pip -q install -U \
    "transformers>=4.49.0" \
    "peft>=0.15.0" \
    "accelerate>=1.0.0" \
    "bitsandbytes>=0.45.0" \
    "datasets>=3.0.0" \
    "evaluate>=0.4.3" \
    rouge_score \
    sentencepiece \
    qwen-vl-utils \
    gradio
```

If Kaggle asks for a restart:

* Restart the session
* Run all cells again

---

## Step 6 — Configure Dataset Path

Update dataset paths if necessary:

```python
KAGGLE_INPUT = Path("/kaggle/input")
```

Make sure your dataset is correctly attached.

---

## Step 7 — Run the Notebook

Run all notebook cells sequentially.

The notebook will:

1. Explore the dataset
2. Build image-markdown pairs
3. Create train/validation splits
4. Fine-tune Qwen2-VL
5. Generate Markdown predictions
6. Evaluate outputs
7. Save results

---

# Training Configuration

Default configuration:

| Parameter    | Value                |
| ------------ | -------------------- |
| Model        | Qwen2-VL-2B-Instruct |
| Quantization | 4-bit                |
| Fine-Tuning  | QLoRA                |
| Split        | 80/20                |
| GPU          | Kaggle T4 x2         |
| Precision    | Mixed Precision      |

---

# Outputs

The notebook saves:

```bash
/kaggle/working/
```

Including:

* LoRA adapters
* Generated Markdown predictions
* Evaluation outputs
* Visual samples

---

# Example Workflow

```text
Document Image
       ↓
Qwen2-VL Encoder
       ↓
QLoRA Fine-Tuning
       ↓
Generated Markdown
```

---

# Results

The model learns to:

* Understand document layout
* Extract textual structure
* Reconstruct formatted Markdown
* Generalize to unseen validation pages

---

# Tech Stack

* Python
* PyTorch
* Hugging Face Transformers
* PEFT
* BitsAndBytes
* Qwen2-VL
* Kaggle GPUs


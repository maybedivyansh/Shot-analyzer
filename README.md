# Smart Media Ingest Tool

An AI-powered application designed to automatically classify, evaluate, and structurally organize mixed media files (including RAW images). Leveraging state-of-the-art vision models and hardware-accelerated processing, the tool efficiently curates datasets or personal photo libraries.

## 🚀 Features

- **Zero-Shot Image Classification:** Uses OpenAI's **CLIP** (ViT-B/32) to map images and text into a shared vector space, allowing you to filter images into your own custom categories organically without requiring pre-training.
- **Aesthetic Scoring:** Uses a dedicated Multi-Layer Perceptron (MLP) aesthetic predictor to evaluate properties like professional composition, sharpness, and harmonic lighting. By default, high-scoring images (> 7.0) are automatically marked as "Best Take" and sorted into a `/Best` sub-folder.
- **Hardware Optimized:** Leverages native GPU acceleration across multiple architectures (Apple MPS for M-series devices, CUDA for Nvidia, scales to CPU as a fallback).
- **RAW Extraction:** Bypasses heavy demosaicing operations by natively extracting pre-rendered JPEG/BITMAP thumbnails embedded within RAW formats (`.dng`, `.arw`, `.cr2`, etc.).
- **Interactive UI:** Built-in Streamlit dashboard to process batches visually.
- **Evaluation Pipeline:** Batch-process thousands of images generating comprehensive checkpoint JSON stat files and automated matplotlib infographics for ML report metrics.

## 🛠️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/SmartOrganizer.git
   cd SmartOrganizer
   ```

2. **Set up a Virtual Environment:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: For PyTorch, follow the [official guide](https://pytorch.org/) to install the correct version for your hardware, e.g., CUDA or macOS MPS).*

## 📖 Usage

### 1. Interactive UI Dashboard

Easily process folders using the included Streamlit application. The dashboard provides an interactive visual log.

```bash
streamlit run app.py
```

**Parameters in UI:**
- **Source Folder:** Directory containing unsorted media.
- **Destination Folder:** Directory where organized categorized media will be output.
- **Categories:** Comma-separated list of expected category labels (e.g., `Portrait, Landscape, Concert`).
- **Confidence Threshold:** If the classification probability is below this threshold, the file lands in an `_UNCERTAIN` folder.

### 2. Evaluation & Graph Generation Suite

If you need to analyze the metrics of your classification accuracy over a large dataset, use the evaluation pipeline. Edit the `SRC_DIR` in `evaluate_thresholds.py` to point to a test folder of images.

**Step A: Run Checkpointing**
Processes every image in your defined source variable and logs the raw logits, aesthetic scores, and timing metrics without copying files.
```bash
python evaluate_thresholds.py
```
*Outputs: `evaluation_results/evaluation_data.json`*

**Step B: Generate ML Graphs**
Reads the checkpoint metrics and outputs 9 publication-ready data visualizations exploring Threshold Sensitivity, Confidence Distributions, Category Heatmaps, and Model Inference Speed.
```bash
python generate_graphs.py
```
*Outputs: 9 cleanly styled PNG graphs in `evaluation_results/`*

## 📊 Evaluation Metrics

The engine balances three primary metric gates to drive sorting logic:

1. **Confidence Score:** The Softmax probability dictating category assignment. Drops below the given threshold (default 0.60) funnel images to uncertainty bins.
2. **Aesthetic Score:** A continuous floating-point evaluation of visual and aesthetic quality (1.0 to 10.0 scale). 
3. **'is_best' Flag:** A deterministic boolean tag. Triggers when an image's Aesthetic Score crosses the optimal threshold (e.g., > 7.0), natively isolating high-tier shots without visual clutter.

---
*Built with PyTorch, CLIP, and Streamlit.*

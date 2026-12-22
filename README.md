# AI-Based Visual Quality Inspection System for Steel Surface Defect Detection

## Overview
This project implements a complete AI-based visual quality inspection system for steel surface defect detection using the **NEU surface defect dataset**. The system includes:

- **CNN from scratch** and **transfer learning** (ResNet18/50) models for defect classification (6+1 defect types + normal).
- **Grad-CAM heatmaps** for visual explanations of model decisions.
- **Uncertainty detection** via softmax entropy, triggering Human Review when uncertainty is high.
- **Intelligent decision agent** that maps predictions to one of four actions: **Accept**, **Rework**, **Reject**, or **Human Review**.
- **Streamlit dashboard** for image upload, prediction confidence display, heatmap visualization, and decision output.
- **JSON decision logging** for audit trail and downstream analytics.

## Dataset: NEU Surface Defect
The NEU surface defect dataset contains steel surface images labeled with defect types. Expected folder structure:

```
NEU_surface_defect/
    train/
        NORMAL/
        SCRATCH/
        DENT/
        INCLUSION/
        PIT/
        ROLLOVER/
        MINOR/
    val/
        NORMAL/
        SCRATCH/
        ...
```

- **Classes**: `NORMAL`, `SCRATCH`, `DENT`, `INCLUSION`, `PIT`, `ROLLOVER`, `MINOR` (7 classes; adjust `CLASS_NAMES` in code if your dataset has exactly 6 defect types without `NORMAL`).
- Images should be standard RGB pictures.

If you do not have the dataset, you can download it from the [NEU Surface Defect Dataset](https://archive.ics.uci.edu/ml/datasets/steel+surface+defects) or any comparable steel defect dataset and place it under the `NEU_surface_defect/` path.

## Requirements
- Python 3.9+
- Packages listed in `requirements.txt`

Install dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

### 1. Prepare the dataset
- Place the NEU surface defect dataset at the path specified in `train.py` and `app.py` (default: `D:\AI-CEP\NEU_surface_defect`).
- Ensure the folder structure includes `train/` and `val/` subfolders with class subfolders.

### 2. Train the model (optional if you already have a pretrained model)
```bash
python train.py
```
This will:
- Load images from `NEU_surface_defect/train` and `NEU_surface_defect/val`.
- Fine-tune a ResNet18 model (or CNN from scratch) for 10 epochs.
- Save the best model weights to `best_steel_defect_model.pth`.

You can change `NUM_EPOCHS`, `LEARNING_RATE`, or transfer model architecture in `train.py`.

### 3. Launch the Streamlit dashboard
```bash
streamlit run app.py
```
The dashboard will open in your default web browser at `http://localhost:8501`.

### 4. Using the dashboard
1. **Upload** a steel surface image (JPG/PNG).
2. View the **predicted class**, **confidence score**, and **entropy** (uncertainty measure).
3. The **intelligent decision agent** will output one of:
   - **Accept** – surface is normal with high confidence.
   - **Rework** – a minor defect detected with medium confidence.
   - **Reject** – a clear defect detected (high or low confidence).
   - **Human Review** – uncertainty too high (entropy > threshold) or ambiguous case.
4. **Grad-CAM heatmap** visualizes the regions of the image the model focused on for its decision.
5. Each decision is automatically appended to `decisions.json` for record-keeping.

### 5. Adjusting thresholds
In the sidebar of the dashboard you can tune:
- **Entropy threshold** – lower values make the system more likely to request Human Review.
- **Confidence high/medium thresholds** – control the boundary between Accept/Rework/Reject.

## Project Structure
```
AI-Visual-Quality-Inspection/
├─ README.md              # This file
├─ requirements.txt       # Python dependencies
├─ model.py               # CNN and transfer learning model definitions
├─ utils.py               # Grad-CAM, entropy, decision agent helpers
├─ train.py               # Training script
├─ app.py                 # Streamlit dashboard
├─ best_steel_defect_model.pth  # Trained model weights (generated after training)
└─ decisions.json         # Log file (generated at runtime)
```

## Technical Details

### Model Architectures
- **CNNSteelDefect**: A simple custom CNN with 4 convolution blocks followed by fully‑connected classifier.
- **get_transfer_model()**: Loads pretrained `torchvision` ResNet18 or ResNet50 and replaces the final `fc` layer for our number of classes. All base layers are frozen initially, then the final layer is fine‑tuned.

### Grad-CAM
- Implemented using the `grad-cam` package.
- Target layer for ResNet18: `model.layer4[-1].conv3` (the last convolution before global average pooling).
- Heatmap is overlaid on the original image with 60% opacity, using OpenCV's `COLORMAP_JET`.

### Uncertainty Detection
- **Entropy** of the softmax probability distribution is computed per prediction.
- If entropy exceeds the configurable threshold (`--entropy-threshold` in sidebar), the decision agent forces **Human Review** regardless of confidence.

### Decision Agent Logic
| Condition                              | Decision      |
|----------------------------------------|---------------|
| Entropy > entropy_threshold             | Human Review  |
| Class == NORMAL & confidence >= high    | Accept        |
| Class == NORMAL & confidence < high     | Human Review  |
| Defect & confidence >= high             | Reject        |
| Defect & medium <= confidence < high    | Rework        |
| Defect & confidence < medium            | Reject        |

### JSON Decision Log Format
Each line in `decisions.json` is a JSON object:
```json
{
  "timestamp": "2026-12-22T14:35:12.894723",
  "image_path": "uploaded_image.jpg",
  "predicted_class": "DENT",
  "confidence": 0.9382,
  "entropy": 0.1274,
  "decision": "Reject"
}
```

## Customization & Extensions
- **Add more defect types**: Update `CLASS_NAMES` in `model.py` and `app.py`, and re‑train.
- **Change model backbone**: Modify `model_name` in `app.py` sidebar or in `train.py`.
- **Integration with PLC/line**: The `decision` output and logged JSON can be consumed by an industrial control system for automated sorting.
- **Uncertainty‑driven data collection**: Predictions flagged as Human Review can be automatically gathered to expand the training set.

## References
- NEU Surface Defect Dataset — UCI Machine Learning Repository.
- Grad-CAM: Visual Explanations from Deep Networks via Gradient‑based Localization (Selvaraju et al., 2017).
- Transfer Learning for Industrial Inspection (various IEEE/ACM papers).
```markdown
# Geospatial QA Pipeline PoC: Krnov Flood Model

## Overview
This repository contains a Proof of Concept (PoC) for an automated QA pipeline designed to detect physical anomalies in flood modeling data.

Inspired by the concept of "Physics-informed Machine Learning," this exploratory project builds a baseline LightGBM classifier to flag computational artifacts (e.g., extreme flood depths predicted on high-elevation terrain) using real geospatial data from Krnov, Czechia.

## Repository Structure
* `data_pipeline.py`: Fetches building footprints/rivers via OSMnx and real elevation data via the OpenTopoData API, then injects heuristic anomalies.
* `qa_model.py`: Performs physics-informed feature engineering (calculating water flow resistance) and trains a cost-sensitive LightGBM classifier.
* `main.py`: The execution entry point that orchestrates the pipeline and generates the interactive visualization.
* `requirements.txt`: Python dependencies required to run the project.

## Installation
1. Clone this repository to your local machine.
2. It is recommended to use a virtual environment. Install the required dependencies:
   ```bash
   pip install -r requirements.txt

```

## How to Run

Execute the main script from your terminal:

```bash
python main.py

```

*Note: The pipeline fetches real-time data from OpenStreetMap and the OpenTopoData API. It may take 1-2 minutes to complete the batch requests. A progress indicator will be displayed in the terminal.*

## Expected Output

Once the script finishes execution, you will see two main outputs:

### 1. Terminal Output (Model Metrics & Feature Importance)

The terminal will display the data fetching progress, followed by the model evaluation results. You will see a standard classification report highlighting the model's recall on the injected artifacts, alongside a Feature Importance ranking table:

```text
==================================================
 Flood Map QA Automation Report (Test Set)
==================================================
              precision    recall  f1-score   support

      Normal       1.00      1.00      1.00      1358
    Artifact       1.00      1.00      1.00        71

...

--- Feature Importance Ranking ---
               Feature  Importance (Splits)
           Elevation_m                  784
   Model_Flood_Depth_m                  264
...

```

### 2. Interactive QA Map (HTML)

The script will automatically generate an interactive map file in your root directory:

* **File:** `Aon_Krnov_QA_Report.html`
* **Action:** Open this file in any web browser.
* **Details:** You will see a dark-themed map of Krnov. The red circles represent the specific building exposures that the AI flagged as "Physics Violations". Clicking on a circle will reveal a popup with its exact elevation, distance to the river, and the contradictory flood depth.

## Current Limitations & Future Work

As a baseline PoC, this project deliberately uses linearly separable heuristics (highly exaggerated elevations and depths) to prove the end-to-end architecture (API fetching -> Feature Engineering -> Tree-based Classification -> Spatial Visualization).

In a production environment, the next steps would include:

1. **Replacing API elevation** with actual high-resolution DEM raster extraction (e.g., Copernicus 30m) via `rasterio`.
2. **Injecting non-linear anomalies** (e.g., micro-terrain inconsistencies, spatial isolation errors) to fully test the limits of the `Anomaly_Risk_Index` feature.


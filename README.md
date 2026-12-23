<div align="center">

<img src="assets/hero-banner.svg" alt="VisionPulse Hero Banner" width="100%" />

<p>
  <a href="https://github.com/kenseiAmit/visionpulse-edge-cnn-compression-suite/actions/workflows/ci.yml">
    <img src="https://github.com/kenseiAmit/visionpulse-edge-cnn-compression-suite/actions/workflows/ci.yml/badge.svg" alt="CI Status" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/PyTorch-Mobile%20XNNPACK-EE4C2C" alt="PyTorch Mobile" />
  <img src="https://img.shields.io/badge/License-MIT-10B981" alt="MIT License" />
</p>

</div>

## Architecture Blueprint

![VisionPulse Architecture Blueprint](docs/images/architecture_blueprint.png)

## Overview

**VisionPulse** is an end-to-end neural network compression and mobile edge deployment suite (`MobileNetV3-Small` household object recognition). Diagnosing post-`BatchNorm2d`/`Hardswish` activation outliers (`622.3` peak range in `features.0..3`, accounting for `0.69%` of weights), it combines **cubic Gradual Magnitude Pruning (`0% -> 35%`)**, **layer-sensitive mixed-precision Static FX INT8 quantization**, **TorchScript freezing**, and **XNNPACK `optimize_for_mobile`**.

- **71.1% Smaller:** `5.96 MB -> 1.72 MB` (`0.60 MB` with Knowledge Distillation)
- **9.22x Faster CPU Inference:** `40.04 ms -> 3.74 ms` (`267.1 FPS` paired / `3.53 ms, 283.4 FPS` standalone)
- **+0.40 pp Higher Top-1 Accuracy:** `88.00% -> 88.40%` mobile (`88.80%` pre-export JIT)

<p align="center">
  <img src="assets/live-demo.svg" alt="VisionPulse Mobile Benchmark" width="92%" />
</p>

## Empirical Diagnostics & Pareto Frontier

| Pareto Frontier | Champion Pipeline Progression |
| :---: | :---: |
| ![Pareto](docs/images/figures/01_pareto_frontier_size_latency_accuracy.png) | ![Progression](docs/images/figures/02_champion_pipeline_progression.png) |
| **Layer Outlier Diagnostic** | **Per-Class Accuracy Heatmap** |
| ![Outliers](docs/images/figures/03_layer_outlier_diagnostic.png) | ![Heatmap](docs/images/figures/04_per_class_accuracy_heatmap.png) |

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v
python deployable_models/inference_benchmark_demo.py
```


### Additional Empirical Telemetry

![Epoch-by-Epoch Compression Training & Gradual Pruning Sparsity](docs/images/figures/05_compression_training_and_sparsity_curves.png)

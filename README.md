# Path Vision

A deep learning framework for vision-based path planning and autonomous navigation.

## Overview

Path Vision is a modular system for processing sensor data and generating navigation paths using computer vision and deep learning techniques. The project includes support for temporal modeling, multi-sensor fusion, and routing algorithms.

## Project Structure

```
path_vision/
├── app/
│   ├── model/              # Neural network models
│   │   ├── backbones/      # Feature extraction backbones (ResNet, etc.)
│   │   ├── fusion/         # Multi-modal sensor fusion modules
│   │   ├── heads/          # Task-specific prediction heads
│   │   ├── losses/         # Loss functions
│   │   └── temporal/       # Temporal modeling components
│   ├── train/              # Training infrastructure
│   │   ├── configs/        # Configuration files
│   │   ├── loops/          # Training loops
│   │   └── eval/           # Evaluation utilities
│   ├── inference/          # Model inference pipeline
│   ├── routing/            # Path planning and routing algorithms
│   ├── sensor_processing/  # Sensor data preprocessing
│   └── visualization/      # Visualization tools
├── datasets/
│   └── bdd100k/            # BDD100K dataset support
└── requirements.txt
```

## Features

- **Modular Architecture**: Flexible model composition with pluggable backbones, fusion layers, and task heads
- **Temporal Modeling**: Support for sequential and temporal data processing
- **Multi-Sensor Fusion**: Integrate data from multiple sensor modalities
- **BDD100K Support**: Built-in support for the Berkeley DeepDrive dataset
- **Training Framework**: Complete training pipeline with configuration management
- **Visualization Tools**: Utilities for visualizing predictions and sensor data

## Installation

1. Clone the repository:

```bash
git clone <repository-url>
cd path_vision
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

### BDD100K

Place the BDD100K dataset in the `datasets/bdd100k/` directory:

```
datasets/bdd100k/
└── 100k/
    ├── train/
    └── val/
```

## Usage

### Training

Configure your training parameters in `app/train/configs/config.yaml` and run:

```bash
python -m app.train.cli
```

### Inference

Run inference on new data:

```bash
python -m app.inference
```

## Configuration

Training and model configurations are managed through YAML files in `app/train/configs/`. Modify `config.yaml` to adjust:

- Model architecture parameters
- Training hyperparameters
- Dataset paths
- Evaluation metrics

## Development

### Adding New Models

1. Implement backbones in `app/model/backbones/`
2. Add fusion modules in `app/model/fusion/`
3. Create task-specific heads in `app/model/heads/`
4. Define loss functions in `app/model/losses/`

### Adding New Datasets

Extend the dataset loading functionality in the appropriate module and update the configuration files.

## License

[Add your license information here]

## Citation

[Add citation information if applicable]

## Contributors

[Add contributor information]

## Acknowledgments

- BDD100K dataset by Berkeley DeepDrive

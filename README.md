# NIWA Next Research

A machine learning framework for renewable energy forecasting using weather station observations, numerical weather prediction (NWP) models, and satellite data.

## Overview

This repository contains the NIWA (New Zealand Institute for Earch Science) Next research codebase for developing and deploying machine learning models to forecast solar radiation and wind speed at weather station locations across New Zealand. The system combines multiple data sources including:

- Weather station observations (10-minute resolution)
- NZCSM (New Zealand Convection Scale Model) forecasts
- Himawari satellite imagery
- Atmospheric circulation parameters (500-850 hPa levels)

## Features

- **Multi-series time series forecasting** using state-of-the-art deep learning models
- **Multiple model architectures**: TiDE, TFT (Temporal Fusion Transformer), TSMixer, DLinear, LSTM, XGBoost
- **Hybrid modeling approach**: Combines climatology, NWP, and MOS (Model Output Statistics) corrections
- **Satellite data integration**: Himawari-8/9 imagery processing with SVD feature extraction
- **Operational inference pipeline** for real-time forecasting
- **Comprehensive evaluation framework** with multiple metrics and baselines

## Repository Structure

```
niwa-next-clean/
├── src/next_research/           # Core library code
│   ├── config/                  # Model configuration files
│   ├── data_processing/         # Data loading and preprocessing
│   ├── inference/               # Inference utilities
│   ├── model/                   # Model implementations
│   └── utils/                   # Utility functions
├── scripts/                     # Training and evaluation scripts
│   ├── config/                  # Configuration files
│   ├── eval/                    # Model evaluation scripts
│   ├── inference/               # Inference scripts
│   ├── query/                   # Data query scripts
│   ├── slurm_scripts/          # HPC job scripts
│   └── train/                   # Training scripts
├── notebooks/                   # Jupyter notebooks for analysis
├── data/                        # Data directory
│   ├── lookup/                  # Station metadata
│   └── model/                   # Trained models and scalers
└── logs/                        # Training logs and checkpoints
```

## Supported Models

### Deep Learning Models
- **TiDE**: Time-series Dense Encoder for long-term forecasting
- **TFT**: Temporal Fusion Transformer with attention mechanisms
- **TSMixer**: MLP-based architecture for multivariate time series
- **DLinear**: Decomposition-based linear model
- **LSTM**: Long Short-Term Memory networks

### Traditional Models
- **XGBoost**: Gradient boosting for tabular data
- **Climatology**: Historical averages baseline
- **NWP**: Direct numerical weather prediction
- **MOS**: Model Output Statistics bias correction

## Variables Supported

- `mean_sfc_dw_sw_flux`: Surface downward shortwave flux (solar radiation)
- `sfc_windspeed`: Surface wind speed
- `sfc_zonal_wind`: Surface zonal wind component (U)
- `sfc_merid_wind`: Surface meridional wind component (V)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-org/niwa-next-clean.git
cd niwa-next-clean
```

2. Create and activate conda environment using the provided environment file:
```bash
conda env create -f env.yml
conda activate next_deployed
```

3. Install the package in development mode:
```bash
pip install -e .
```

### Environment Details

The `env.yml` file includes all necessary dependencies:
- **Deep Learning**: PyTorch, PyTorch Lightning, TensorBoard
- **Time Series**: Darts, U8darts, Prophet, TBATS
- **Machine Learning**: XGBoost, LightGBM, Scikit-learn, CatBoost
- **Data Processing**: Pandas, NumPy, Xarray, NetCDF4
- **Geospatial**: Cartopy, GeoPandas, Rasterio
- **Visualization**: Matplotlib, Plotly, Bokeh
- **HPC**: CUDA libraries for GPU acceleration

## Quick Start

### Training a Model

Train a multi-series TiDE model for solar radiation forecasting:

```bash
python scripts/train/train_wind_solar.py \
    -model tide \
    -varname mean_sfc_dw_sw_flux \
    -locs "1905,2006,3925,5535" \
    -experiment "36hours" \
    -retrain True \
    -circulation True
```

### Running Inference

Perform inference on trained models:

```bash
python scripts/inference/inference_solar.py \
    -locs "1905,2006,3925" \
    -model_name "mean_sfc_dw_sw_flux_multiseries_tide_36hours"
```

### Model Evaluation

Evaluate model performance with hyperparameter optimization:

```bash
python scripts/eval/hyper_param_optimization_solar.py \
    -locs "1905,2006,3925" \
    -model tide
```

## Configuration

### Training Configuration (`scripts/config/training.yaml`)
- Site lists for solar and wind stations
- Data paths and preprocessing settings
- Model training parameters

### Inference Configuration (`scripts/config/inference.yaml`)
- Operational data paths
- Model configuration paths
- Output directories

## Data Sources

### Weather Station Data
- 10-minute resolution observations
- Variables: temperature, humidity, wind, solar radiation
- Quality controlled and gap-filled data

### NWP Data (NZCSM)
- High-resolution numerical weather predictions
- Multiple atmospheric levels and variables
- Bias-corrected using MOS techniques

### Satellite Data (Himawari)
- Visible and infrared imagery
- Bands: B03 (visible), B09 (water vapor), B13 (infrared)
- SVD-based feature extraction for dimensionality reduction

## Model Architecture

The system uses a hierarchical approach:

1. **Base Models**: Climatology and raw NWP forecasts
2. **MOS Correction**: Statistical bias correction of NWP
3. **Deep Learning**: Advanced models using all available features
4. **Ensemble**: Combination of multiple model outputs

### Feature Engineering
- **Past Covariates**: Historical observations from multiple stations
- **Future Covariates**: NWP forecasts, climatology, MOS corrections
- **Static Covariates**: Station metadata (lat, lon, elevation)
- **Atmospheric Features**: 500-850 hPa circulation parameters

## Performance Metrics

- **RMSE**: Root Mean Square Error
- **MAE**: Mean Absolute Error
- **MAPE**: Mean Absolute Percentage Error
- **R²**: Coefficient of determination
- **Quantile metrics**: For probabilistic forecasts

## HPC Integration

The system is designed for high-performance computing environments:

- **SLURM job scripts** for distributed training
- **GPU acceleration** support
- **Parallel data processing** with Dask
- **Checkpoint management** for long-running jobs

## Notebooks

- `paper_plots.ipynb`: Generate publication-quality plots
- `train.ipynb`: Interactive model training
- `test_inference.ipynb`: Test inference pipeline
- `prep_graph_dataset.ipynb`: Prepare graph-based datasets

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is developed by NIWA (National Institute of Water and Atmospheric Research) for renewable energy forecasting research.

## Contact

- **Author**: Bryce Chen (bryce.chen@niwa.co.nz)
- **Organization**: NIWA, New Zealand

## Citation

If you use this code in your research, please cite:

```bibtex
@software{niwa_next_research,
  title={NIWA Next Research: Machine Learning for Renewable Energy Forecasting},
  author={Bryce, Chen},
  organization={National Institute of Water and Atmospheric Research},
  email={chenbinkg@hotmail.com},
  year={2024},
  url={https://github.com/your-org/niwa-next-clean}
}
```

## Acknowledgments

This research is supported by NIWA's renewable energy forecasting program and utilizes data from:
- New Zealand's automatic weather station network
- NZCSM numerical weather prediction system
- Himawari satellite imagery from JMA/MSC

# Small helper script to get you going from scratch on Maui

module purge
module load NIWA
module load Miniforge3/24.3.0-0
source $(conda info --base)/etc/profile.d/conda.sh
conda deactivate

conda create -n next
conda activate next
mamba install -c pytorch -c conda-forge lightning pytorch u8darts-all xarray dask netCDF4 bottleneck flox numbagg iris scipy geopy matplotlib numpy optuna oracledb pandas paramiko scikit-learn tensorboard xgboost xskillscore affine cartopy cmocean colormaps cycler eofs geopandas ipython python-dateutil rasterio sqlalchemy
    
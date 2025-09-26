#!/bin/bash
#SBATCH --job-name=Next_impute_rad
#SBATCH --cpus-per-task=20
#SBATCH --mem=100G
#SBATCH --account=niwa0004
#SBATCH --partition=nesi_prepost
#SBATCH --time=23:00:00
#SBATCH --ntasks=1
#SBATCH --mail-user=tristan.meyers@niwa.co.nz
#SBATCH --mail-type=ALL
#SBATCH --output log/%j-%x.out
#SBATCH --error log/%j-%x.out


module purge
module load NIWA
module load Anaconda3/2023.07-GCC-7.1.0
source $(conda info --base)/etc/profile.d/conda.sh
conda deactivate

conda activate wx

python impute_historical.py --varname "mean_sfc_dw_sw_flux"
python impute_historical.py --varname "mean_u10m"
python impute_historical.py --varname "mean_v10m"
python impute_historical.py --varname "mean_sfc_temp"

conda deactivate

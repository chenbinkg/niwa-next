#!/bin/bash
#SBATCH --job-name=Next_impute
#SBATCH --partition=hgx
#SBATCH --time=48:00:00
#SBATCH --mem=300G
#SBATCH --cpus-per-task=1
#SBATCH --gpus-per-node=A100:1
#SBATCH --account=niwa03712
#SBATCH --ntasks=1
#SBATCH --mail-user=tristan.meyers@niwa.co.nz
#SBATCH --mail-type=ALL

#SBATCH --output log/%j-%x.out
#SBATCH --error log/%j-%x.out


module purge
module load NeSI
module load Miniconda3/22.11.1-1 
module load cuDNN/8.8.0.121-CUDA-12.0.0 

source $(conda info --base)/etc/profile.d/conda.sh 
conda deactivate

nvidia-smi

conda activate wx

python impute_historical.py --varname "mean_sfc_dw_sw_flux"
python impute_historical.py --varname "mean_u10m"
python impute_historical.py --varname "mean_v10m"
python impute_historical.py --varname "mean_sfc_temp"

conda deactivate
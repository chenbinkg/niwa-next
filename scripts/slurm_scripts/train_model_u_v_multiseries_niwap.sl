#!/bin/bash -e
#SBATCH --job-name=NextV
#SBATCH --account=niwap03661
#SBATCH --time=12:30:00         # Walltime (HH:MM:SS)  2hr
#SBATCH --mem=12GB
#SBATCH --cpus-per-task=1
# #SBATCH --partition=gpu,hgx
#SBATCH --array=1-1                     # Array jobs
## SBATCH --gpus-per-node=nvidia_a100_1g.10gb:1
#SBATCH --gpus-per-node=A100:1
#SBATCH --nodelist=wmg102
#SBATCH --output=/nesi/nobackup/niwa03661/renewables/slurm_logs/%x_%j.out
#SBATCH --error=/nesi/nobackup/niwa03661/renewables/slurm_logs/%x_%j.out
#SBATCH --partition=niwa_work
#SBATCH --cluster=maui_ancil

#3 A100 and 7 small A100 for 102
#4 A100 for 101
module purge
module load NeSI
module load Miniconda3/22.11.1-1 
module load cuDNN/8.8.0.121-CUDA-12.0.0 

source $(conda info --base)/etc/profile.d/conda.sh 
conda deactivate
nvidia-smi

conda activate /nesi/project/niwa03661/my_conda_env
export PYTHONPATH="/nesi/project/niwa03661/next/next_research/:${PYTHONPATH}"
echo "$PYTHONPATH"

cd /nesi/project/niwa03661/next/next_research
pip install -e .

PROJ_FOLDER="/nesi/project/niwa03661/next/next_research/scripts"
VAR_NAME="sfc_merid_wind" #"sfc_zonal_wind", "sfc_merid_wind"
MODEL="tide" # dlinear, lstm, tft, xgb, tide, tsmixer
# LOCS=('18437,41330,26607') 
LOCS=('1905,2006,3925,5535,11234,15752,15876,18125,18183,18437,18464,18593,18594,21938,21963,24926,24945,25119,25643,26117,26163,26381,26607,26958,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389') # Full model
# '18437' '41330' '26607'

# locations completed training: # 26958, 23899
LOC_ID=${LOCS[$SLURM_ARRAY_TASK_ID - 1]}
EXPERIMENT="36hours" # NoCirculationParam, CirculationParamAll, CirculationParamRHTemp
RETRAIN="True"
CIRCULATION="True"
SAVE_HIST="True"
STATIC_COV="True"
# wind:
# 1905,  2006,  3925,  5535, 11234, 15752, 15876, 18125, 18183, 18437, 18464, 18593, 18594, 21938, 21963, 24926, 24945, 25119, 25643, 25726, 
# 26117, 26163, 26381, 26607, 26958, 31620, 37852, 38057, 38224, 38619, 39564, 40980, 40981, 40983, 40984, 40985, 40986, 41077, 41282,
# 41330, 41351, 41382, 41389
# less data: 40981, 40986, 40985, 41077, 40984, 41282, 41351, 41382, 41389, 41330
# no radiation: 25726, 38224, 40983
# ablation study: 18437, 41330, 26607
echo "Running job for string: $LOC_ID"
echo "SLURM_ARRAY_TASK_ID $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
echo "--station $LOC_ID"
echo "-model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -retrain $RETRAIN -circulation $CIRCULATION -save_hist $SAVE_HIST -use_static_covariate $STATIC_COV"

python ${PROJ_FOLDER}/train/train_wind_solar.py -model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -retrain $RETRAIN -circulation $CIRCULATION -save_hist $SAVE_HIST -use_static_covariate $STATIC_COV
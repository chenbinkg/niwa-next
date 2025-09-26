#!/bin/bash -e
#SBATCH --job-name=NowcastingSolarNiwaP
#SBATCH --account=niwap03661
#SBATCH --time=12:30:00         # Walltime (HH:MM:SS)  2hr
#SBATCH --mem=12GB
#SBATCH --cpus-per-task=1
# #SBATCH --partition=gpu,hgx
#SBATCH --array=1-1                     # Array jobs
#SBATCH --gpus-per-node=A100:1
#SBATCH --output=/nesi/nobackup/niwa03661/renewables/slurm_logs/%x_%j.out
#SBATCH --error=/nesi/nobackup/niwa03661/renewables/slurm_logs/%x_%j.out
#SBATCH --partition=niwa_work
#SBATCH --cluster=maui_ancil

module purge
module load NeSI
module load Miniconda3/22.11.1-1 
module load cuDNN/8.8.0.121-CUDA-12.0.0 

source $(conda info --base)/etc/profile.d/conda.sh 
conda deactivate
nvidia-smi

conda activate /nesi/project/niwa03661/my_conda_env


PROJ_FOLDER="/nesi/project/niwa03661/renewables/next/next_research/"
VAR_NAME="mean_sfc_dw_sw_flux"
MODEL="tsmixer" # dlinear, lstm, tft, xgb, tide, tsmixer
# LOCS=('1905' '2006' '3925' '5535' '11234' '15752' '15876' '17067' '17244' '17603' '17838' '18125' '18183' '18437' '18464' '18593' '18594' '21938' '21963' '23872' '23899' '24120' '24926' '24945' '25119' '25643' '26117' '26163' '26381' '26607' '26958' '31620' '37852' '38057' '38619' '39564' '40981' '40986' '40985' '41077' '40984' '41282' '41351' '41382' '41389' '41330')
# LOCS=('18464,23899,26958') # 23899
# LOCS=('5535,17067,23872,25643,3925,24945,24120,26117,37852,21938,17838,2006,15876,21963,26381,15752') #Transfer Learning 16sites
# LOCS=('5535,17067,23872,25643,3925,24945,24120,26117,37852,21938,17838,2006,15876,21963,26381,15752,18125,41077,1905,38057,41389') #Transfer Learning 21sites
# LOCS=('1905,2006,3925,5535,11234,15752,15876,17067,17244,17603,17838,18125,18183,18437,18593,18594,21938,21963,23872,24120,24926,24945,25119,25643,26117,26163,26381,26607,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389,42975') #Transfer Learning 45sites
# LOCS=('18464,23899,26958')
LOCS=('1905,2006,3925,5535,11234,15752,15876,17067,17244,17603,17838,18125,18183,18437,18464,18593,18594,21938,21963,23872,23899,24120,24926,24945,25119,25643,26117,26163,26381,26607,26958,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389,42975') # Full model
# 26958, 23899, 18464

# locations completed training: # 26958, 23899
LOC_ID=${LOCS[$SLURM_ARRAY_TASK_ID - 1]}
EXPERIMENT="CirculationParamRHTemp" # NoCirculationParam, CirculationParamAll, CirculationParamRHTemp
RETRAIN="True"
CIRCULATION="True"
SAVE_HIST="True"
# solar:
# 1905, 2006, 3925, 5535, 11234, 15752, 15876, 17067, 17244, 17603, 17838, 18125, 18183, 18437, 18464, 18593, 18594, 21938, 21963, 23872, 23899, 24120, 24926, 24945, 25119, 25643, 26117, 26163, 26381, 26607, 26958, 31620, 37852, 38057, 38619, 39564
# less data: 40981, 40986, 40985, 41077, 40984, 41282, 41351, 41382, 41389, 41330
# ablation study: 23899, 26958, 18464
echo "Running job for string: $LOC_ID"
echo "SLURM_ARRAY_TASK_ID $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
echo "--station $LOC_ID"
echo "-model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -retrain $RETRAIN -circulation $CIRCULATION -save_hist $SAVE_HIST"

python ${PROJ_FOLDER}/train_solar_multiseries.py -model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -retrain $RETRAIN -circulation $CIRCULATION -save_hist $SAVE_HIST
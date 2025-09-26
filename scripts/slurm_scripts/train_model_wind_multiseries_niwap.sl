#!/bin/bash -e
#SBATCH --job-name=EvalWind36hours
#SBATCH --account=niwap03661
#SBATCH --time=12:30:00         # Walltime (HH:MM:SS)  2hr
#SBATCH --mem=24GB
#SBATCH --cpus-per-task=1
# #SBATCH --partition=gpu,hgx
#SBATCH --array=1-1                     # Array jobs
## SBATCH --gpus-per-node=nvidia_a100_1g.10gb:1
#SBATCH --gpus-per-node=A100:1
#SBATCH --nodelist=wmg101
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

PROJ_FOLDER="/nesi/project/niwa03661/next/next_research/scripts"
VAR_NAME="sfc_windspeed"
MODEL="tide" # dlinear, lstm, tft, xgb, tide, tsmixer
# LOCS=('18437,41330,26607') 
# LOCS=('1905,2006,3925,5535,11234,15752,15876,18125,18183,18437,18464,18593,18594,21938,21963,24926,24945,25119,25643,26117,26163,26381,26607,26958,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389') # Full model
# '18437' '41330' '26607'

# new transfer learning test sites
# LOCS=(24976,37381,40751,36733,37047)

# LOCS=(1905,2006,3925,5535,11234,15752,15876,18125,18183,18437,18464,18593,18594,21938,21963,24926,24945,25119,25643,26117,26163,26381,26607,26958,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389,1056,1340,3715,5823,18234,23934,25162,26104,35704,36106,36157,36593,36645,36914,37382,37656,37662,37850,37920,39224,39661,39845,39944,40256,40639,40750,40845,40982,41200,41212,41237,41262,41352,41559,42704,42899,43251,43342) # exclude tl sites
# LOCS=(1905,2006,3925,5535,11234,15752,15876,18125,18183,18437,18464,18593,18594,21938,21963,24926,24945,25119,25643,26117,26163,26381,26607,26958,31620,37852,38057,38619,39564,40980,40981,40984,40985,40986,41077,41282,41330,41351,41382,41389,1056,1340,3715,5823,18234,23934,24976,25162,26104,35704,36106,36157,36593,36645,36733,36914,37047,37381,37382,37656,37662,37850,37920,39224,39661,39845,39944,40256,40639,40750,40751,40845,40982,41200,41212,41237,41262,41352,41559,42704,42899,43251,43342) # new full model

# removed 26492, 38974

# singleseries model for new transfer learning test sites
# LOCS=(24976 37381 40751 36733 37047)
# LOCS=(24976 37381 40751 36733 37047)

# Palmerston North: 21963 (wind), Kaitaia: 17067 (solar)
LOCS=(21963)

# locations completed training: # 26958, 23899
LOC_ID=${LOCS[$SLURM_ARRAY_TASK_ID - 1]}
EXPERIMENT="36hours"
# multiseries: NoCirculationParam, CirculationParamAll, CirculationParamRHTemp, 36hours_FullExclTL, 36hours_Full
# singleseries: 36hoursS
RETRAIN="False"
# CIRCULATION="True"
# SAVE_HIST="True"
# STATIC_COV="True"

# Stride set to be 12hours: 12*6 = 72
STRIDE=72
# Output legnth to be 4hour: 4*6 = 24
# Output legnth to be 36hour: 36*6 = 216
# Output legnth to be 6days: 6*24*6 = 864, or 144hours
OUTPUT_LENGTH=216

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
echo "-model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -stride $STRIDE -output_length $OUTPUT_LENGTH -retrain $RETRAIN"

python ${PROJ_FOLDER}/train/train_wind_solar.py -model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -stride $STRIDE -output_length $OUTPUT_LENGTH -retrain $RETRAIN
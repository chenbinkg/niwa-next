#!/bin/bash -e
#SBATCH --job-name=OptimzerWindTide
#SBATCH --account=niwap03661
#SBATCH --time=12:30:00         # Walltime (HH:MM:SS)  2hr
#SBATCH --mem=24GB
#SBATCH --cpus-per-task=1
# #SBATCH --partition=gpu,hgx
#SBATCH --array=1-5                     # Array jobs
#SBATCH --gpus-per-node=A100:1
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
MODEL="tide" # dlinear, lstm, tft, tide, tsmixer

# singleseries model for new transfer learning test sites
# LOCS=(24976 37381 40751 36733 37047)
LOCS=(24976 37381 40751 36733 37047)

# locations completed training: # 41330, 41351, 41382, 41389
LOC_ID=${LOCS[$SLURM_ARRAY_TASK_ID - 1]}
EXPERIMENT="36hoursOpt" # NoCirculationParam, CirculationParamAll, CirculationParamAll_ExclSfcWindMos
CIRCULATION="True"

echo "Running job for string: $LOC_ID"
echo "SLURM_ARRAY_TASK_ID $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
echo "--station $LOC_ID"
echo "-model $MODEL -loc $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -circulation $CIRCULATION"

python ${PROJ_FOLDER}/eval/hyper_param_optimization.py -model $MODEL -locs $LOC_ID -varname $VAR_NAME -experiment $EXPERIMENT -circulation $CIRCULATION

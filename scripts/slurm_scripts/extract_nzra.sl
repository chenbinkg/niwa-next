#!/bin/bash -e
#SBATCH --job-name=NZRAExtractLevU    # job name (shows up in the queue)
#SBATCH --account=niwa03661
#SBATCH --partition=milan
#SBATCH --time=28:00:00         # Walltime (HH:MM:SS)  2hr
#SBATCH --array=1-8                     # Array jobs
#SBATCH --mem-per-cpu=8G --cpus-per-task=26
#SBATCH --output=/nesi/nobackup/niwa03661/renewables/slurm_logs/%x_%j.out
#SBATCH --error=/nesi/nobackup/niwa03661/renewables/slurm_logs/%x_%j.out

module purge
module load NeSI
module load Miniconda3/22.11.1-1 

source $(conda info --base)/etc/profile.d/conda.sh 
conda deactivate

conda activate /nesi/project/niwa03661/my_conda_env
export PYTHONPATH="/nesi/project/niwa03661/next/next_research/:${PYTHONPATH}"
echo "$PYTHONPATH"

cd /nesi/project/niwa03661/next/next_research
# pip install -e .

# LOCS=('1905' '2006' '3925' '5535' '11234' '15752' '15876' '17067'
#        '17244' '17603' '17838' '18125' '18183' '18437' '18464'
#        '18593' '18594' '21938' '21963' '23872' '23899' '24120'
#        '24926' '24945' '25119' '25643' '25726' '26117' '26163'
#        '26381' '26607' '26958' '31620' '37852' '38057' '38224'
#        '38619' '39564' '40980' '40981' '40983' '40984' '40985'
#        '40986' '41077' '41282' '41330' '41351' '41382' '41389'
#        '42975') 
#51 sites
# LOCS=(1905 3925 2006)

# LOCS=(1056 1340 3715 5823 18234 23934 24976 25162 25777 26104 
# 26492 31832 35704 36106 36157 36593 36645 36733 36914 37047 
# 37381 37382 37656 37662 37850 37920 38974 39224 39661 39845 
# 39944 40256 40639 40750 40751 40845 40982 41200 41212 41237 
# 41262 41352 41559 42704 42899 43251 43342)
#47 solar sites

# LOCS=(1056 1340 3715 5823 18234 23934 24976 25162 26104 26492 
# 35704 36106 36157 36593 36645 36733 36914 37047 37381 37382 
# 37656 37662 37850 37920 38974 39224 39661 39845 39944 40256 
# 40639 40750 40751 40845 40982 41200 41212 41237 41262 41352 
# 41559 42704 42899 43251 43342)
#45 wind sites

LOCS=(BPE0331 LTN0331 NMA0331 TWC2201 TWH0331 WDV1101 WWD1102 WWD1103) 
# wind: BPE0331 LTN0331 NMA0331 TWC2201 TWH0331 WDV1101 WWD1102 WWD1103 
# wind no nzra data: GOR0331 HRP2201 LTN2201 WIL0331 WVY1101
# solar no nzra data: EDG0331 KOE1101

PROJ_FOLDER="/nesi/project/niwa03661/next/next_research"
# LOCS=(36733 36914)
CURRENT_LOC=${LOCS[$SLURM_ARRAY_TASK_ID - 1]}
VAR_NAME="std_lev_u_notB" 
# std_lev_u_notB, std_lev_v_notB, std_lev_w, std_lev_temp, std_lev_rh
# "mean_sfc_dw_sw_flux" "sfc_merid_wind" "sfc_zonal_wind"
DATASET="nzra"
EXTRACT_METHOD="local"

echo "Running job for string: $VAR_NAME of $CURRENT_LOC, dataset $DATASET"
echo "SLURM_ARRAY_TASK_ID $SLURM_ARRAY_TASK_ID of $SLURM_ARRAY_TASK_COUNT"
echo "-loc $CURRENT_LOC -varname $VAR_NAME -dataset $DATASET -extract_method $EXTRACT_METHOD"

python ${PROJ_FOLDER}/src/next_research/data_processing/next_data.py -loc $CURRENT_LOC -varname $VAR_NAME -dataset $DATASET -extract_method $EXTRACT_METHOD
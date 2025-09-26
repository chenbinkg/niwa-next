import os
import xarray as xr
import pandas as pd
import xskillscore as xs
import numpy as np
import darts
from darts.timeseries import TimeSeries
from dask.distributed import Client

import yaml
import sys
import pathlib
import os
import argparse
import xskillscore as xs
sys.path.append('..')
from next_research.data_processing.next_data import NextData
from next_research.model.model import Model
from next_research.utils.data_procesing import train_test_split_xarray

if __name__ == '__main__':
    # Read in CLI
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--varname', 
        type = str, 
        help = 'Name of the variable to impute on the historical timeseries'
        )
    parser.add_argument(
        '--locs', 
        type = str, 
        help = 'agent_no comma separated string to perform imputation'
        )
    parser.add_argument(
        '--single_point_nwp', 
        type = str, 
        default="False", 
        help = 'whether to use single point nwp'
        )
    parser.add_argument(
        '--save_model', 
        type = str, 
        default="False", 
        help = 'whether to use single point nwp'
        )
    parser.add_argument(
        '--save_imputed_obs', 
        type = str, 
        default="False", 
        help = 'whether to use single point nwp'
        )
    parser.add_argument(
        '--model_hist_csv', 
        type = str, 
        default="/nesi/project/niwa03661/renewables/data/data/impute_model/model_hist.csv", 
        help = 'imputation model history file path'
        )
    args = parser.parse_args()
    varname = args.varname
    single_point_nwp = eval(args.single_point_nwp)
    save_model = eval(args.save_model)
    save_imputed_obs = eval(args.save_imputed_obs)
    model_hist_csv = args.model_hist_csv
    lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent # scripts/ folder
    training_config_file = f"{lib_path}/config/training.yaml"
    #  load data extract configurations
    with open(training_config_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        f.close()
    old_sites = config["old_sites"]
    agent_nos = args.locs.split(",")
    # loop by location to generate imputation model
    for loc in agent_nos:
        if str(loc) in ['999', '6238']:
            pass
        else:
            print(f'Processing for {varname} for site {loc}')
            nextdata = NextData(varname=varname, loc=loc)
            try:
                # check if old site: old sites needs 12hour time shift due to query problem
                if int(loc) in old_sites:
                    time_shift = True
                else:
                    time_shift = False
                nextdata.load_obs(time_shift=time_shift)
            except IndexError as e:
                print(f'-------------------!!! There are no observations for site {loc}. Skipping. It is recommended to remove this dataset.')
                next
            # Extract the data from the NZRA if it does not exist already
            if not os.path.exists(nextdata.extracted_nzra_path):
                nextdata.extract_nzra()
            if not os.path.exists(nextdata.imputed_obs_data_dir):
                next
            else:
                # instantiate models
                model_nwp = Model(varname=varname, loc=loc, model='nwp')
                model_climo =  Model(varname=varname, loc=loc, model='climatology')
                model_mos = Model(varname=varname, loc=loc, model='mos')

                # fit them 
                model_climo.model.fit()
                model_nwp.model.fit(latest_forecast=False, single_point_nwp=single_point_nwp)

                # Get a dataaraay of the site observations.
                observations = nextdata.site_observations

                # Generate predictors for imputation. Predictors are climatology, and NZRA.
                predictions_climo = model_climo.model.predict(observations)
                predictions_nwp = model_nwp.model.predict(observations)

                # Align the time dimensions of these
                predictions_climo, predictions_nwp = xr.align(predictions_climo, predictions_nwp)

                # Generate predictors
                training_cutoff = '2018-01-01'

                X = xr.merge([predictions_climo, predictions_nwp]).sel(time = slice(None, training_cutoff))
                y = observations.dropna('time').sel(time = slice(None, training_cutoff))
                
                
                # Align these on the time dimension
                X_subset, y_subset = xr.align(X, y)
                
                # create mos mpath
                if single_point_nwp:
                    model_file_name = f"{varname}_{loc}_mos-xgboost_singlepoint.json"
                    mpath = os.path.join(model_mos.model.model_dir, model_file_name)
                else:
                    model_file_name = f"{varname}_{loc}_mos-xgboost.json"
                    mpath = None

                size_of_targets = len(y_subset.time.values)
                if size_of_targets < 1000:

                    print(f'---------- !!! There is too little data prior to {training_cutoff} for site: {loc} to generate an imputation. Skipping this site. ')
                else:
                    # Generate trainig and testing datasets
                    X_train, X_test, y_train, y_test = train_test_split_xarray(X_subset, y_subset,  test_size=0.2, random_state=42)
                    
                    # Check that the size of the training dataset is at least 1000. 
                    size_of_test_dataset = len(X_train.time.values)
                    if not size_of_test_dataset < 1000:

                        # Fit the MOS, which uses xgboost
                        model_mos.model.fit(X_train, X_test, y_train, y_test, mpath=mpath, save_model=save_model)

                        # Generate prediction for test dataset
                        preds = model_mos.model.predict(X_test)
                        preds = preds.rename_vars({"mos":varname})
                        preds, y_test = xr.align(preds, y_test)
                        r2_score = xs.r2(preds, y_test).to_array().mean().item()
                        mae = xs.mae(preds, y_test).to_array().mean().item()
                        rmse = xs.rmse(preds, y_test).to_array().mean().item()
                        print(f'{varname} {loc} - R2: {r2_score:.2f}, MAE: {mae:.3f}, RMSE: {rmse:.3f}')
                        df_hist_new = pd.DataFrame(
                            {
                                "agent_no": loc,
                                "model_file": model_file_name,
                                "R2": r2_score,
                                "MAE": mae,
                                "RMSE": rmse
                            }, index=[0]
                        )
                        if os.path.exists(model_hist_csv):
                            df_hist = pd.read_csv(model_hist_csv)
                            df_hist = pd.concat([df_hist, df_hist_new], axis=0)
                        else:
                            df_hist = df_hist_new
                        
                        df_hist.to_csv(model_hist_csv, index=False)
                        
                        # Impute and save historical obs.
                        X = xr.merge([predictions_climo, predictions_nwp]) # get full input time range
                        # Align these on the time dimension
                        X_full, observations_full = xr.align(X, observations)
                        model_mos.model.impute_obs(observations_full, X_full, save=save_imputed_obs)
                    else:
                        print(f'---------- !!! There is too little data prior to {training_cutoff} for site: {loc} to generate an imputation. Skipping this site. ')








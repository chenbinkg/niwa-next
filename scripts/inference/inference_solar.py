import xarray as xr
import pandas as pd
import numpy as np
# from darts.models import  TFTModel
from darts.dataprocessing.transformers import Scaler
import torch
import glob
torch.set_float32_matmul_precision('medium')
import json
import argparse
import pathlib
import sys
import datetime
import os

from next_research.data_processing.next_data import NextData
from next_research.model.model import Model
from next_research.utils.data_procesing import convert_to_timeseries
from next_research.utils.utilities import save_scaler_model, load_scaler_model, save_json, wrap_up_model_config_json
from next_research.utils.evaluate import run_historical_forecast, generate_prediction_results
from next_research.utils.evaluate import save_prediction_results, save_metrics, run_prediction
from next_research.utils.find_nearest import find_adj_station

class InferenceSolar:
    '''
    Perform inference on solar sites
    '''
    def __init__ (self, loc):
        self.loc = loc
    

    def generate_mos(self, loc, varname):
        '''
        Generate mos prediction based on location (must have observation)
        '''
        nextdata = NextData(loc = loc, varname = varname)
        nextdata.load_obs(imputed = True)

        # instantiate models
        model_nwp = Model(varname = varname, loc = loc, model = 'nwp')
        model_climo =  Model(varname = varname, loc = loc, model = 'climatology')
        model_mos = Model(varname = varname, loc = loc, model = 'mos')

        # fit them 
        model_climo.model.fit()
        model_nwp.model.fit(latest_forecast=False)
        model_mos.model.load_model()

        observations = nextdata.site_observations

        # Generate Climatology and NWP predictions for the obersvation period
        predictions_climo = model_climo.model.predict(observations)
        predictions_nwp = model_nwp.model.predict(observations)

        # Make sure that all the timesteps of the predictors are the same. 
        predictions_climo, predictions_nwp, observations = xr.align(
            predictions_climo, 
            predictions_nwp, 
            observations
            )

        # generate mos-corrected forecast from the mos model.
        mos_predictors = xr.merge([predictions_climo, predictions_nwp])
        mos = model_mos.model.predict(mos_predictors)
        return mos, predictions_climo, observations

    def train(locs, varname, model, experiment=None, retrain=True, use_circulation=False, save_hist=False):
        # slurm_id = os.environ["SLURM_JOB_ID"]
        train_locs = locs.split(",")
        # call model
        train_model = Model(varname = varname, loc="multiseries", model=model, experiment=experiment)
        
        if experiment is None:
            model_json_file = f"model_config_{varname}_multiseries_{model}.json"
        else:
            model_json_file = f"model_config_{varname}_multiseries_{model}_{experiment}.json"
        
        model_json_path = os.path.join(
                    train_model.model.model_dir,  model_json_file
                    )
        
        series_list = []
        val_series_list = []
        test_series_list = []
        future_covariate_list = []
        val_future_covariate_list = []
        test_future_covariate_list = []
        past_covariates_list = []
        val_past_covariates_list = []
        test_past_covariates_list = []
        past_covariates_scaler_dict = {}
        future_covariates_scaler_dict = {}
        series_scaler_dict = {}
        past_covariates_dict = {}
        future_covariates_dict = {}
        series_dict = {}

        # same past covariate sites for all solar sites
        # drop nan past covariates: obs sites which has shorter time span in collecting obs
        loc_list = [
            5535, 17067, 23872, 25643, 3925, 24945, 24120, 26117, 37852, 
            21938, 17838, 2006, 15876, 21963, 26381, 15752
            ]
        nextdata = NextData(loc = "multiseries", varname = varname)
        past_covariates_all = nextdata.generate_past_covariates_from_obs()
        null_counts = past_covariates_all.to_dataframe().isnull().sum().sort_values()
        null_vars = null_counts[null_counts>0].index.tolist()
        non_null_vars = null_counts[null_counts==0].index.tolist()
        non_select_vars = [e for e in non_null_vars if int(e.split("_")[0]) not in loc_list]
        past_covariates_all = past_covariates_all.drop_vars(null_vars)
        past_covariates_all = past_covariates_all.drop_vars(non_select_vars)

        for loc in train_locs:
            # 500_850hpa atmospheric circulation predictors
            if experiment == "CirculationParamRH":
                parameters = ["std_lev_rh"]
            elif experiment == "CirculationParamRHTemp":
                parameters = ["std_lev_rh", "std_lev_temp"]
            elif experiment == "CirculationParamTemp":
                parameters = ["std_lev_temp"]
            elif experiment == "CirculationParamWind":
                parameters = ["std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
            elif experiment == "CirculationParamAll":
                parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
            else:
                parameters = ["std_lev_rh", "std_lev_temp"] # use best combination as in CirculationParamRHTemp

            spatial_feats = []
            for param in parameters:
                nxt = NextData(loc = loc, varname = param)
                nxt.extract_nzra_feature()
                spatial_feats.append(nxt.extracted_features)
            extracted_500_850hpa = xr.merge(spatial_feats)

            # data preparation
            # generate mos for the target site
            mos, predictions_climo, observations = generate_mos(loc, varname)

            # declare and generate the series and covariates
            nextdata = NextData(loc = loc, varname = varname)
            lat, lon, height = nextdata.get_site_info()

            future_covariates = xr.merge(
                [
                    mos, 
                    predictions_climo,
                    # mos_future
                ]
            )

            # check if to use circulation data as future covariates
            if use_circulation:
                future_covariates = xr.merge([future_covariates, extracted_500_850hpa])

            series = observations
            # make sure the time aligns
            future_covariates, series, past_covariates = xr.align(
                future_covariates, 
                series, 
                past_covariates_all
            )

            # Define a training/testing split
            if use_circulation:
                training_start = pd.to_datetime('2017-01-01') # limit due to missing data before 2017
                training_split = pd.to_datetime('2018-04-01') # 2018-01-01 (original 5 months validation)
            else:
                training_start = None
                training_split = pd.to_datetime('2018-01-01') # 2018-01-01 (original 5 months validation)
            validation_split = pd.to_datetime('2018-06-01') # no change

            X_train = future_covariates.sel( time = slice(training_start, training_split))
            y_train = series.sel( time = slice(training_start, training_split))
            z_train = past_covariates.sel( time = slice(training_start, training_split))

            X_val = future_covariates.sel(time = slice(training_split + pd.Timedelta(24, 'H'), validation_split))
            y_val = series.sel(time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))
            z_val = past_covariates.sel( time = slice(training_split+ pd.Timedelta(24, 'H'), validation_split))

            X_test = future_covariates.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), None))
            y_test = series.sel(time = slice(validation_split + pd.Timedelta(24, 'H'), None))
            z_test = past_covariates.sel( time = slice(validation_split + pd.Timedelta(24, 'H'), None))

            if experiment is None:
                x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}.save"
                y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}.save"
                z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}.save"
            else:
                x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}_{experiment}.save"
                y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}_{experiment}.save"
                z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}_{experiment}.save"
            
            if retrain == True:
                # create scaler models
                X_scaler= Scaler()
                y_scaler=Scaler()
                z_scaler=Scaler()
                
                # fit scaler models
                X_train_scaled = X_scaler.fit_transform(convert_to_timeseries(X_train))
                z_train_scaled = z_scaler.fit_transform(convert_to_timeseries(z_train))
                y_train_scaled = y_scaler.fit_transform(
                    convert_to_timeseries(y_train).with_static_covariates(
                    pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )
                )

                # save scaler models
                save_scaler_model(X_scaler, os.path.join(train_model.model.model_dir, x_scaler_fname))
                save_scaler_model(y_scaler, os.path.join(train_model.model.model_dir, y_scaler_fname))
                save_scaler_model(z_scaler, os.path.join(train_model.model.model_dir, z_scaler_fname))
            else:
                with open(model_json_path) as f:
                    model_config_json = json.load(f)

                    print("loaded model config json: ", model_config_json)
                    if loc in model_config_json["future_covariates_scaler"]:
                        x_scaler_fname = model_config_json["future_covariates_scaler"][loc]
                        X_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, x_scaler_fname))
                        X_train_scaled = X_scaler.transform(convert_to_timeseries(X_train))
                    else:
                        # for transfer learning
                        X_scaler= Scaler()
                        X_train_scaled = X_scaler.fit_transform(convert_to_timeseries(X_train))
                        save_scaler_model(X_scaler, os.path.join(train_model.model.model_dir, x_scaler_fname))

                    if loc in model_config_json["series_scaler"]:
                        y_scaler_fname = model_config_json["series_scaler"][loc]
                        y_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, y_scaler_fname))
                        y_train_scaled = y_scaler.transform(
                            convert_to_timeseries(y_train).with_static_covariates(
                            pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                            )
                        )
                    else:
                        # for transfer learning
                        y_scaler=Scaler()
                        y_train_scaled = y_scaler.fit_transform(
                            convert_to_timeseries(y_train).with_static_covariates(
                            pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                            )
                        )
                        save_scaler_model(y_scaler, os.path.join(train_model.model.model_dir, y_scaler_fname))
                    
                    if loc in model_config_json["past_covariates_scaler"]:
                        z_scaler_fname = model_config_json["past_covariates_scaler"][loc]
                        z_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, z_scaler_fname))
                        z_train_scaled = z_scaler.transform(convert_to_timeseries(z_train))
                    else:
                        # for transfer learning
                        z_scaler=Scaler()
                        z_train_scaled = z_scaler.fit_transform(convert_to_timeseries(z_train))
                        save_scaler_model(z_scaler, os.path.join(train_model.model.model_dir, z_scaler_fname))

            # perform scaler transform
            X_val_scaled = X_scaler.transform(convert_to_timeseries(X_val))
            X_test_scaled = X_scaler.transform(convert_to_timeseries(X_test))

            z_val_scaled = z_scaler.transform(convert_to_timeseries(z_val))
            z_test_scaled = z_scaler.transform(convert_to_timeseries(z_test))

            y_val_scaled = y_scaler.transform(
                convert_to_timeseries(y_val).with_static_covariates(
                    pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                )
            )

            y_test_scaled = y_scaler.transform(
                convert_to_timeseries(y_test).with_static_covariates(
                    pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                )
            )

            # save data to list
            series_list.append(y_train_scaled)
            val_series_list.append(y_val_scaled)
            test_series_list.append(y_test_scaled)
            future_covariate_list.append(X_train_scaled)
            val_future_covariate_list.append(X_val_scaled)
            test_future_covariate_list.append(X_test_scaled)
            past_covariates_list.append(z_train_scaled)
            val_past_covariates_list.append(z_val_scaled)
            test_past_covariates_list.append(z_test_scaled)
            # save data to dictionaries
            past_covariates_scaler_dict[loc] = z_scaler_fname
            future_covariates_scaler_dict[loc] = x_scaler_fname
            series_scaler_dict[loc] = y_scaler_fname
            past_covariates_dict[loc] = z_train_scaled.columns.tolist()
            future_covariates_dict[loc] = X_train_scaled.columns.tolist()
            series_dict[loc] = y_train_scaled.columns.tolist()
        # # Custom modification to make the timestamp in the name of the model
        # timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
        # model_name = model.model.model_params['model_name']
        # model.model.model_params['model_name'] = f'{slurm_id}_{model_name}_MOS_alldata_pastcovars_scaled_{timestamp}' 
        # model.model.model_params['pl_trainer_kwargs'] = {"accelerator": "gpu", "devices": -1}

        # search for existence of model already trained
        workd_dir = str(train_model.model.model_params["work_dir"])
        model_name = train_model.model.model_params['model_name']
        checkpoint_dir = f"{workd_dir}/{model_name}"
        if model == "xgb":
            # direct model path method for regression models
            model_file = glob.glob(checkpoint_dir)
        else:
            # checkpoint method for non-regression models
            model_file = glob.glob(f"{checkpoint_dir}/_model.pth.tar")

        if len(model_file)>0 and retrain == False:
            # load trained model if retrain flag is off
            train_model.model.load_model(mpath=workd_dir, model_name=model_name)
            print("loaded trained model checkpoint ", model_file[0])
        else:
            # train model
            model_param1 = train_model.model.model_params.copy()
            model_config_json = wrap_up_model_config_json(
                past_covariates_scaler = past_covariates_scaler_dict,
                future_covariates_scaler = future_covariates_scaler_dict,
                series_scaler = series_scaler_dict,
                past_covariates = past_covariates_dict, 
                future_covariates = future_covariates_dict,
                series = series_dict,
                model = model, 
                model_params = model_param1, 
                mpath = str(train_model.model.mpath)
            )
            print(model_config_json)

            if retrain == True:
                save_json(
                    model_json_path, 
                    model_config_json
                )

            train_model.model.fit(
                series = series_list,
                future_covariates = future_covariate_list,
                val_series = val_series_list,
                val_future_covariates = val_future_covariate_list,
                past_covariates = past_covariates_list,
                val_past_covariates = val_past_covariates_list,
                GPU = True, # if you have access to a GPU
                #params = {...}, # you can add your own parameter dictionary here. It needs to have all the minimum requirements for the model though
            )

        # load model from checkpoint for best performance
        train_model.model.load_model(mpath=workd_dir, model_name=model_name)
        print("loaded trained model checkpoint ", workd_dir)
        if "likelihood" in train_model.model.model_params:
            num_samples = 100
            quantiles = [0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95]
        else:
            num_samples = 1
            quantiles = []
        # run evaluation location by location
        for i, loc in enumerate(train_locs):
            pred = run_prediction(
                train_model.model.fitted_model, 
                series = test_series_list[i], 
                cov_past = test_past_covariates_list[i], 
                cov_future = test_future_covariate_list[i], 
                forecast_horizon = train_model.model.model_params["output_chunk_length"], 
                input_chunk_length = train_model.model.model_params["input_chunk_length"],
                output_chunk_length = train_model.model.model_params["output_chunk_length"],
                stride=train_model.model.model_params["output_chunk_length"],
                num_samples=num_samples
            )
            with open(model_json_path) as f:
                model_config_json = json.load(f)
                if loc in model_config_json["future_covariates_scaler"]:
                    x_scaler_fname = model_config_json["future_covariates_scaler"][loc]
                else:
                    # for transfer learning
                    if experiment is None:
                        x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}.save"
                    else:
                        x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}_{experiment}.save"
                
                if loc in model_config_json["series_scaler"]:
                    y_scaler_fname = model_config_json["series_scaler"][loc]
                else:
                    # for transfer learning
                    if experiment is None:
                        y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}.save"
                    else:
                        y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}_{experiment}.save"
                
                if loc in model_config_json["past_covariates_scaler"]:
                    z_scaler_fname = model_config_json["past_covariates_scaler"][loc]
                else:
                    # for transfer learning
                    if experiment is None:
                        z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}.save"
                    else:
                        z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}_{experiment}.save"

                X_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, x_scaler_fname))
                y_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, y_scaler_fname))
                z_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, z_scaler_fname))
                print("loaded scaler models.")

            results, metrics_scores = generate_prediction_results(
                pred = pred, 
                y_scaler = y_scaler, 
                actual_scaled = test_series_list[i], 
                nwp_scaler = X_scaler, 
                nwp_scaled = test_future_covariate_list[i],
                quantiles = quantiles
            )

            if save_hist:
                metrics_file_path = os.path.join(train_model.model.model_folder, "model_history.csv")
                save_metrics(
                    loc = loc, 
                    varname = varname, 
                    model = model, 
                    experiment = experiment,
                    model_params = train_model.model.model_params, 
                    metrics_scores = metrics_scores, 
                    file_path = metrics_file_path            
                )
            
            model_name = train_model.model.model_params["model_name"]
            results_file_path = os.path.join(train_model.model.model_folder, f"{model_name}_{loc}_results.csv")
            save_prediction_results(
                results = results, 
                file_path = results_file_path
            )



if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-model",
        type=str,
        help="Type of model to train.",
    )

    parser.add_argument(
        "-locs",
        type=str,
        help="Which agent numbers to train for"
    )

    parser.add_argument(
        "-varname",
        type=str,
        help="Which variable to train"
    )

    parser.add_argument(
        "-experiment",
        type=str,
        help="Experiment name, no space"
    )

    parser.add_argument(
        "-retrain",
        type=str,
        help="True or False"
    )

    parser.add_argument(
        "-circulation",
        type=str,
        help="True or False, whether to use 500_850hPa parameters"
    )

    parser.add_argument(
        "-save_hist",
        type=str,
        help="True or False, whether to add eval results to model history"
    )
    args = parser.parse_args()
    model = args.model
    locs = args.locs
    varname = args.varname
    if args.experiment.lower() == "none":
        experiment = None
        print("No experiment, use standard model!")
    else:
        experiment = args.experiment
    retrain = eval(args.retrain)
    circulation = eval(args.circulation)
    save_hist = eval(args.save_hist)
    train(
        locs=locs, 
        varname=varname, 
        model=model, 
        experiment=experiment, 
        retrain=retrain, 
        use_circulation=circulation,
        save_hist=save_hist
        )
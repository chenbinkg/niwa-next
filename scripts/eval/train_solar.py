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

sys.path.append('..')
from next_research.data_processing.next_data import NextData
from next_research.model.model import Model
from next_research.utils.data_procesing import convert_to_timeseries
from next_research.utils.utilities import save_scaler_model, load_scaler_model, save_json, wrap_up_model_config_json
from next_research.utils.evaluate import run_historical_forecast, generate_prediction_results
from next_research.utils.evaluate import save_prediction_results, save_metrics, run_prediction
from next_research.utils.find_nearest import find_adj_station

def generate_mos(loc, varname):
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

def generate_multi_mos_future_covariate(loc, varname):
    # TO-DO: change this to future covariates using respective mos predictors
    candidate_locs = [
        1905, 2006, 3925, 5535, 11234, 15752, 15876, 17067, 17244, 17603, 17838, 
        18125, 18183, 18437, 18464, 18593, 18594, 21938, 21963, 23872, 23899, 
        24120, 24926, 24945, 25119, 25643, 26117, 26163, 26381, 26607, 26958, 
        31620, 37852, 38057, 38619, 39564
        ]
    # find nearest locations and generate mos predictors
    adj_agents = find_adj_station(loc, candidate_locs)
    adj_agents = [e for e in adj_agents if e != int(loc)]
    mos_adjs = []
    for mos_loc in adj_agents:
        mos_x, _, _ = generate_mos(mos_loc, varname)
        mos_x = mos_x.rename({"mos": f"mos_{mos_loc}"})
        mos_adjs.append(mos_x)
    mos_future = xr.merge(mos_adjs)
    return mos_future

def train(loc, varname, model, experiment=None, retrain=True, use_circulation=False):
    # slurm_id = os.environ["SLURM_JOB_ID"]
    # call model
    train_model = Model(varname = varname, loc=loc, model=model, experiment=experiment)

    # if experiment is None:
    #     x_scaler_fname = f"x_scaler_{varname}_{loc}.save"
    #     y_scaler_fname = f"y_scaler_{varname}_{loc}.save"
    #     z_scaler_fname = f"z_scaler_{varname}_{loc}.save"
    #     model_json_file = f"model_config_{varname}_{loc}.json"
    # else:
    #     x_scaler_fname = f"x_scaler_{varname}_{loc}_{experiment}.save"
    #     y_scaler_fname = f"y_scaler_{varname}_{loc}_{experiment}.save"
    #     z_scaler_fname = f"z_scaler_{varname}_{loc}_{experiment}.save"
    #     model_json_file = f"model_config_{varname}_{loc}_{experiment}.json"
    
    if experiment is None:
        x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}.save"
        y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}.save"
        z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}.save"
        model_json_file = f"model_config_{varname}_{loc}_{model}.json"
    else:
        x_scaler_fname = f"x_scaler_{varname}_{loc}_{model}_{experiment}.save"
        y_scaler_fname = f"y_scaler_{varname}_{loc}_{model}_{experiment}.save"
        z_scaler_fname = f"z_scaler_{varname}_{loc}_{model}_{experiment}.save"
        model_json_file = f"model_config_{varname}_{loc}_{model}_{experiment}.json"
    
    model_json_path = os.path.join(
                train_model.model.model_dir,  model_json_file
                )
    
    # 500_850hpa atmospheric circulation predictors
    # parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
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
        parameters = ["std_lev_rh", "std_lev_temp"]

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
    past_covariates = nextdata.generate_past_covariates_from_obs()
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
    
#     future_covariates = xr.merge([predictions_nwp[f'{varname}_{loc}'], predictions_climo])

    # drop nan past covariates: obs sites which has shorter time span in collecting obs
    loc_list = [
        5535, 17067, 23872, 25643, 3925, 24945, 24120, 26117, 37852, 
        21938, 17838, 2006, 15876, 21963, 26381, 15752
        ]
    null_counts = past_covariates.to_dataframe().isnull().sum().sort_values()
    null_vars = null_counts[null_counts>0].index.tolist()
    non_null_vars = null_counts[null_counts==0].index.tolist()
    non_select_vars = [e for e in non_null_vars if int(e.split("_")[0]) not in loc_list]
    past_covariates = past_covariates.drop_vars(null_vars)
    past_covariates = past_covariates.drop_vars(non_select_vars)

    series = observations
    # make sure the time aligns
    future_covariates, series, past_covariates = xr.align(
        future_covariates, 
        series, 
        past_covariates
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
    
    if retrain == True:
        # create scaler models
        X_scaler= Scaler()
        y_scaler=Scaler()
        z_scaler=Scaler()
        
        # fit scaler models
        X_train_scaled = X_scaler.fit_transform(convert_to_timeseries(X_train))
        y_train_scaled = y_scaler.fit_transform(convert_to_timeseries(y_train))
        z_train_scaled = z_scaler.fit_transform(convert_to_timeseries(z_train))

        # save scaler models
        save_scaler_model(X_scaler, os.path.join(train_model.model.model_dir, x_scaler_fname))
        save_scaler_model(y_scaler, os.path.join(train_model.model.model_dir, y_scaler_fname))
        save_scaler_model(z_scaler, os.path.join(train_model.model.model_dir, z_scaler_fname))
    else:
         with open(model_json_path) as f:
            model_config_json = json.load(f)

            print("loaded model config json: ", model_config_json)
            x_scaler_fname = model_config_json["future_covariates_scaler"]
            y_scaler_fname = model_config_json["series_scaler"]
            z_scaler_fname = model_config_json["past_covariates_scaler"]

            X_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, x_scaler_fname))
            y_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, y_scaler_fname))
            z_scaler = load_scaler_model(os.path.join(train_model.model.model_dir, z_scaler_fname))

    # perform scaler transform
    X_val_scaled = X_scaler.transform(convert_to_timeseries(X_val))
    X_test_scaled = X_scaler.transform(convert_to_timeseries(X_test))
    
    y_val_scaled = y_scaler.transform(convert_to_timeseries(y_val))
    y_test_scaled = y_scaler.transform(convert_to_timeseries(y_test))

    z_val_scaled = z_scaler.transform(convert_to_timeseries(z_val))
    z_test_scaled = z_scaler.transform(convert_to_timeseries(z_test))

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
            past_covariates_scaler = z_scaler_fname,
            future_covariates_scaler = x_scaler_fname,
            series_scaler = y_scaler_fname,
            past_covariates = z_train_scaled.columns.tolist(), 
            future_covariates = X_train_scaled.columns.tolist(), 
            series = y_train_scaled.columns.tolist(),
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
            series = y_train_scaled,
            future_covariates = X_train_scaled,
            val_series = y_val_scaled,
            val_future_covariates = X_val_scaled,
            past_covariates = z_train_scaled,
            val_past_covariates = z_val_scaled,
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
    pred = run_prediction(
        train_model.model.fitted_model, 
        series = y_test_scaled, 
        cov_past = z_test_scaled, 
        cov_future = X_test_scaled, 
        forecast_horizon = train_model.model.model_params["output_chunk_length"], 
        input_chunk_length = train_model.model.model_params["input_chunk_length"],
        output_chunk_length = train_model.model.model_params["output_chunk_length"],
        stride=train_model.model.model_params["output_chunk_length"],
        num_samples=num_samples
    )

    results, metrics_scores = generate_prediction_results(
        pred, 
        y_scaler, 
        y_test_scaled, 
        X_scaler, 
        X_test_scaled,
        quantiles = quantiles
    )

    metrics_file_path = os.path.join(train_model.model.model_folder, "model_history.csv")
    save_metrics(
        loc, 
        varname, 
        model, 
        experiment,
        train_model.model.model_params, 
        metrics_scores, 
        metrics_file_path
    )
    
    model_name = train_model.model.model_params["model_name"]
    results_file_path = os.path.join(train_model.model.model_folder, f"{model_name}_results.csv")
    save_prediction_results(
        results, 
        results_file_path
    )


    
    # tft = TFTModel(**model.model.model_params)

    # tft.fit(
    #     series = y_train_scaled,
    #     future_covariates = X_train_scaled,
    #     val_series = y_val_scaled,
    #     val_future_covariates = X_val_scaled,
    #     past_covariates = z_train_scaled,
    #     val_past_covariates = z_val_scaled,
    #     verbose=True
    # )



if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-model",
        type=str,
        help="Type of model to train.",
    )

    parser.add_argument(
        "-loc",
        type=str,
        help="Which agent number to train for"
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
        help="True or False"
    )
    args = parser.parse_args()
    model = args.model
    loc = args.loc
    varname = args.varname
    if args.experiment.lower() == "none":
        experiment = None
        print("No experiment, use standard model!")
    else:
        experiment = args.experiment
    retrain = eval(args.retrain)
    circulation = eval(args.circulation)
    train(loc, varname, model, experiment, retrain, circulation)
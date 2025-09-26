import xarray as xr
import pandas as pd
import numpy as np
from darts.models import  TFTModel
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

def generate_mos(loc, varname):
    # data preparation
    # works for sites with both wind and solar irradiation observations
    uwind = NextData(loc = loc, varname = 'sfc_zonal_wind')
    vwind = NextData(loc = loc, varname = 'sfc_merid_wind')
    srad = NextData(loc = loc, varname = 'mean_sfc_dw_sw_flux')

    uwind.load_obs(imputed = True)
    vwind.load_obs(imputed = True)
    srad.load_obs(imputed = True)

    lat, lon, height = uwind.get_site_info()

    # instantiate models for u
    model_nwp_u = Model(varname = 'sfc_zonal_wind', loc =loc, model = 'nwp')
    model_climo_u =  Model(varname = 'sfc_zonal_wind', loc =loc, model = 'climatology')
    model_mos_u = Model(varname = 'sfc_zonal_wind', loc = loc, model = 'mos')

    # instantiate models for v
    model_nwp_v = Model(varname = 'sfc_merid_wind', loc =loc, model = 'nwp')
    model_climo_v =  Model(varname = 'sfc_merid_wind', loc =loc, model = 'climatology')
    model_mos_v = Model(varname = 'sfc_merid_wind', loc = loc, model = 'mos')

    # fit them 
    model_climo_u.model.fit()
    model_nwp_u.model.fit(latest_forecast=False)
    model_mos_u.model.load_model()

    model_climo_v.model.fit()
    model_nwp_v.model.fit(latest_forecast=False)
    model_mos_v.model.load_model()

    observations_u = uwind.site_observations
    observations_v = vwind.site_observations
    observations_srad = srad.site_observations

    # Generate Climatology and NWP predictions for the obersvation period
    predictions_climo_u = model_climo_u.model.predict(observations_u)
    predictions_nwp_u = model_nwp_u.model.predict(observations_u)

    # Make sure that all the timesteps of the predictors are the same. 
    predictions_climo_u, predictions_nwp_u, observations_u = xr.align(
        predictions_climo_u, 
        predictions_nwp_u, 
        observations_u
        )

    # generate mos-corrected forecast from the mos model.
    mos_predictors_u = xr.merge([predictions_climo_u, predictions_nwp_u])
    mos_u = model_mos_u.model.predict(mos_predictors_u)

    ## V
    # Generate Climatology and NWP predictions for the obersvation period
    predictions_climo_v = model_climo_v.model.predict(observations_v)
    predictions_nwp_v = model_nwp_v.model.predict(observations_v)

    # Make sure that all the timesteps of the predictors are the same. 
    predictions_climo_v, predictions_nwp_v, observations_v = xr.align(
        predictions_climo_v, 
        predictions_nwp_v, 
        observations_v
    )

    # generate mos-corrected forecast from the mos model.
    mos_predictors_v = xr.merge(
        [
            predictions_climo_v, 
            predictions_nwp_v
        ]
    )
    mos_v = model_mos_v.model.predict(mos_predictors_v)
    return mos_u, mos_v, predictions_climo_u, predictions_climo_v, observations_u, observations_v, observations_srad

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

    for loc in train_locs:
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
            parameters = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"] # use best combination as in CirculationParamAll

        spatial_feats = []
        for param in parameters:
            nxt = NextData(loc = loc, varname = param)
            nxt.extract_nzra_feature()
            spatial_feats.append(nxt.extracted_features)
        extracted_500_850hpa = xr.merge(spatial_feats)

        mos_u, mos_v, predictions_climo_u, predictions_climo_v, observations_u, observations_v, observations_srad = generate_mos(loc, varname)

        # declare and generate the series and covariates
        nextdata = NextData(loc = loc, varname = 'sfc_zonal_wind')
        lat, lon, height = nextdata.get_site_info()

        past_covariates = xr.merge(
            [
                observations_u, 
                observations_v, 
                observations_srad
            ]
        )
        future_covariates = xr.merge(
            [
                np.sqrt(mos_u**2 + mos_v**2), 
                np.sqrt(predictions_climo_u**2 + predictions_climo_v**2)
            ]
        )

        # check if to use circulation data as future covariates
        if use_circulation:
            future_covariates = xr.merge([future_covariates, extracted_500_850hpa])

        # future_covariates = xr.merge([predictions_nwp[f'{varname}_{loc}'], predictions_climo])
        series = np.sqrt(
            observations_u.sfc_zonal_wind**2 + observations_v.sfc_merid_wind**2
            ).to_dataset(name = 'sfc_windspeed')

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
        validation_split = pd.to_datetime('2018-06-01') # 2018-06-01 until 2019-03-01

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
                convert_to_timeseries(y_train)).with_static_covariates(
                    pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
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

        y_val_scaled = y_scaler.transform(convert_to_timeseries(y_val)).with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                    )
        y_test_scaled = y_scaler.transform(convert_to_timeseries(y_test)).with_static_covariates(
                        pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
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

    # Custom modification to make the timestamp in the name of the model
    # model = Model(varname = varname, loc=loc, model=model)
    
    # timestamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
    # model_name = model.model.model_params['model_name']
    # model.model.model_params['model_name'] = f'{slurm_id}_{model_name}_{loc}_covars=u-v-srad_ReGLU_hiddencontinuoussize1024_{timestamp}' 
    # model.model.model_params['pl_trainer_kwargs'] = {"accelerator": "gpu", "devices": -1}
    # model.model.model_params['n_epochs'] = 20
    # model.model.model_params['batch_size'] = 50
    # model.model.model_params['hidden_continuous_size'] = 1024
#    model.model.model_params['feed_forward'] = 'ReGLU'
    if model != "xgb":
        # reassign epoch and batch size for non-regression models for windspeed
        train_model.model.model_params['n_epochs'] = 20
        train_model.model.model_params['batch_size'] = 50
    if model == "tft":
        # set hidden continuous size for windspeed tft model only
        train_model.model.model_params['hidden_continuous_size'] = 1024
    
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
    # determine number of samples
    if "likelihood" in train_model.model.model_params:
        num_samples = 100
        quantiles = [0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95]
    else:
        num_samples = 1
        quantiles = []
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
            normalizer = 1,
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
        default=None,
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
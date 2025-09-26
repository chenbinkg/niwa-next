import joblib
import json
import os

def save_scaler_model(scaler, scaler_filename):
    joblib.dump(scaler, scaler_filename)
    return

def load_scaler_model(scaler_filename):
    scaler = joblib.load(scaler_filename)
    return scaler

def save_json(json_path, json_data):
    with open(json_path, "w") as outfile:
        json.dump(json_data, outfile, indent=4, sort_keys=False)
        print(f"saved json done: {json_path}")

def wrap_up_model_config_json(
        past_covariates_scaler,
        future_covariates_scaler,
        series_scaler,
        past_covariates, 
        future_covariates, 
        series,
        model, 
        varname,
        experiment,
        model_params, 
        mpath
    ):
    '''wrap up model info and save in json, key columns
    past_covariates_scaler: scaler model name for past_covariate
    past_covariates: past_covariates feature list
    future_covariates_scaler: scaler model name for future_covariate
    future_covariates: future_covariates feature list
    series_scaler: scaler model name for series
    series: series name
    model: model algorithm name
    model_params: model parameters
    mpath: model path
    '''
     # remove parameters which cannnot be saved to json file
    if "lr_scheduler_cls" in model_params.keys():
        del model_params["lr_scheduler_cls"]
    if "work_dir" in model_params.keys():
        del model_params["work_dir"]
    if "likelihood" in model_params.keys():
        del model_params["likelihood"]
    if "quantiles" in model_params.keys():
        del model_params["quantiles"]
    if "lags_future_covariates" in model_params.keys():
        del model_params["lags_future_covariates"]
    
    model_config_json = {}
    model_config_json["past_covariates_scaler"] = past_covariates_scaler
    model_config_json["future_covariates_scaler"] = future_covariates_scaler
    model_config_json["series_scaler"] = series_scaler
    model_config_json["past_covariates"] = past_covariates
    model_config_json["future_covariates"] = future_covariates
    model_config_json["series"] = series
    model_config_json["model"] = model
    model_config_json["varname"] = varname
    model_config_json["experiment"] = experiment
    model_config_json["model_params"] = model_params
    model_config_json["mpath"] = mpath
    return model_config_json
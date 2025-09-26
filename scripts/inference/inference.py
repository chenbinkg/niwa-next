import xarray as xr
import pandas as pd
import numpy as np
import yaml
import torch
import glob
torch.set_float32_matmul_precision('medium')
import json
import argparse
import pathlib
import sys
import time
import os
import logging
from darts import TimeSeries, concatenate
from darts.metrics import mse, mape, rmse, r2_score

from next_research.model.model import Model
from next_research.utils.data_procesing import convert_to_timeseries
from next_research.utils.utilities import load_scaler_model
from next_research.utils.evaluate import save_prediction_results
from next_research.utils.data_procesing import interp_time_of_dataset

logging.getLogger("pytorch_lightning.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning.accelerators.cuda").setLevel(logging.WARNING)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
_logger = logging.getLogger()

class Inference:
    '''
    Perform inference on solar and wind sites
    Required input information:
    - varname: accepts "mean_sfc_dw_sw_flux", "sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"
    - ops_dir: for main dir containing models and data
    - model directories:
    1. climatology model: netcdf
    1. nowcast model directory
    2. scaler model directory
    - input data directories including 
    1. NZRA: netcdf (in case need to fit climo model)
    2. NZCSM: netcdf
    3. imputed obervations: csv
    - output_dir: output directory for results
    - model_json_path: model_config json path
    - ls_path: meta data file for land_station, includes height, lon, lat.
    '''
    def __init__ (
            self, 
            varname, 
            ops_dir=None,
            imputed_obs_data_dir=None, 
            extracted_nzcsm_dir=None,
            extracted_nzra_dir=None,
            climo_model_dir=None, 
            mos_model_dir=None,
            nowcast_model_dir=None,
            scaler_model_dir=None,
            output_dir=None,
            model_json_path=None,
            ls_path=None
            ):
        self.varname = varname
        self.ops_dir = ops_dir
        self.imputed_obs_data_dir = imputed_obs_data_dir
        self.extracted_nzcsm_dir = extracted_nzcsm_dir
        self.climo_model_dir = climo_model_dir
        self.extracted_nzra_dir = extracted_nzra_dir
        self.mos_model_dir = mos_model_dir
        self.model_json_path = model_json_path
        self.nowcast_model_dir = nowcast_model_dir
        self.scaler_model_dir = scaler_model_dir
        self.output_dir = output_dir
        self.ls_path = ls_path
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent # next_research folder (code level)
        # root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1] # root folder (for data)
        self.config = {}
        config_file = f"{lib_path}/config/inference.yaml"
        #  load data extract configurations
        with open(config_file) as f:
            self.config["data-config"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        # use paths from config instead if they are not defined in the inputs
        if ops_dir is None:
            self.ops_dir = self.config["data-config"]["ops_dir"]
        if imputed_obs_data_dir is None:
            self.imputed_obs_data_dir = self.config["data-config"]["imputed_obs_data_dir"]
            self.imputed_obs_data_dir = os.path.join(self.ops_dir, self.imputed_obs_data_dir)
        if extracted_nzcsm_dir is None:
            self.extracted_nzcsm_dir = self.config["data-config"]["extracted_nzcsm_dir"]
            self.extracted_nzcsm_dir = os.path.join(self.ops_dir, self.extracted_nzcsm_dir)
        if climo_model_dir is None:
            self.climo_model_dir = self.config["data-config"]["climo_model_dir"]
            self.climo_model_dir = os.path.join(self.ops_dir, self.climo_model_dir)
        if extracted_nzra_dir is None:
            self.extracted_nzra_dir = self.config["data-config"]["extracted_nzra_dir"]
            self.extracted_nzra_dir = os.path.join(self.ops_dir, self.extracted_nzra_dir)
        if mos_model_dir is None:
            self.mos_model_dir = self.config["data-config"]["mos_model_dir"]
            self.mos_model_dir = os.path.join(self.ops_dir, self.mos_model_dir)
        if model_json_path is None:
            if self.varname == "mean_sfc_dw_sw_flux":
                self.model_json_path = self.config["data-config"]["model_json_path_solar"]
            elif self.varname == "sfc_windspeed":
                self.model_json_path = self.config["data-config"]["model_json_path_windspeed"]
            elif self.varname == "sfc_zonal_wind":
                self.model_json_path = self.config["data-config"]["model_json_path_uwind"]
            elif self.varname == "sfc_merid_wind":
                self.model_json_path = self.config["data-config"]["model_json_path_vwind"]
            else:
                _logger.error(f"model json path not defined for {self.varname}")
                raise NotImplementedError(f"model json path not implemented for {self.varname}")
            self.model_json_path = os.path.join(self.ops_dir, self.model_json_path)
        if nowcast_model_dir is None:
            self.nowcast_model_dir = self.config["data-config"]["nowcast_model_dir"]
            self.nowcast_model_dir = os.path.join(self.ops_dir, self.nowcast_model_dir)
        if scaler_model_dir is None:
            self.scaler_model_dir = self.config["data-config"]["scaler_model_dir"]
            self.scaler_model_dir = os.path.join(self.ops_dir, self.scaler_model_dir)
        if output_dir is None:
            self.output_dir = self.config["data-config"]["output_dir"]
            self.output_dir = os.path.join(self.ops_dir, self.output_dir)
        os.makedirs(self.output_dir, exist_ok=True)
        if ls_path is None:
            self.ls_path = self.config["data-config"]["ls_path"]
            self.ls_path = os.path.join(self.ops_dir, self.ls_path)
        self.df_ls = pd.read_csv(self.ls_path, index_col="AGENT_NO")
        

    def load_imputed_obs(self, loc, varname):
        '''read imputed observation data and convert to xarray'''
        try:
            # read already imputed data
            obs_file = os.path.join(self.imputed_obs_data_dir, f'obs_{varname}_{loc}_imputed.csv')
            obs = pd.read_csv(obs_file)
            _logger.info(f'Already imputed observation data shape {obs.shape} for site {loc}')
            obs = obs.rename(
                columns={f'imputed_{varname.lower()}':varname}
                ).set_index("time")
            obs = obs[varname].to_xarray().to_dataset()
            obs = obs.assign_coords({'time':pd.to_datetime(obs['time'].values)})
            return obs
        except:
            _logger.error(f"imputed obs data not found for {loc}")
            raise Exception(f"---------- !!! imputed obs data loading error for {loc} "
                            f"Please check the configurations.")
        

    def load_input_data(self, loc, varname):
        '''
        Load input data for climatology, imputed observations and mos
        Get read for future and past covariate data prep
        '''
        # instantiate models
        model_nwp = Model(varname = varname, loc = loc, model = 'nwp')
        model_climo =  Model(varname = varname, loc = loc, model = 'climatology')
        model_mos = Model(varname = varname, loc = loc, model = 'mos')

        # fit them 
        model_climo.model.fit(
            climo_model_dir = self.climo_model_dir,
            extracted_nzra_dir = self.extracted_nzra_dir
        )
        model_nwp.model.fit(
            latest_forecast=True, 
            extracted_nzcsm_dir=self.extracted_nzcsm_dir
            )
        mos_model_name = f"{varname}_{loc}_mos-xgboost.json"
        mos_mpath = os.path.join(self.mos_model_dir, str(loc), mos_model_name)
        model_mos.model.load_model(
                mpath=mos_mpath
            )
        # load imputed observation data
        observations = self.load_imputed_obs(loc, varname)

        # Create a timeseries of the future time range
        feat0 = list(model_nwp.model.fitted_model.keys())[0]
        future_obs = model_nwp.model.fitted_model[feat0].to_dataset()

        # Generate Climatology and NWP predictions for the obersvation period
        predictions_climo = model_climo.model.predict(future_obs)
        predictions_nwp = model_nwp.model.predict(future_obs)

        # Make sure that all the timesteps of the predictors are the same. 
        predictions_climo, predictions_nwp = xr.align(
            predictions_climo, 
            predictions_nwp
            )
        
        # generate mos-corrected forecast from the mos model.
        mos_predictors = xr.merge([predictions_climo, predictions_nwp])
        mos = model_mos.model.predict(mos_predictors)

        return predictions_climo, observations, mos
    
    def data_prep_solar(self, loc, varname, extracted_500_850hpa):
        '''
        Generate input data for solar by location
        Including future covariates and target series
        '''
        predictions_climo, observations, mos = self.load_input_data(
            loc=loc,
            varname=varname
            )
        # _logger.info(f"mos: {mos}")
        # _logger.info(f"climo: {predictions_climo}")
        future_covariates = xr.merge(
                [
                    mos, 
                    predictions_climo,
                    # mos_future
                ]
            )
        # _logger.info(f"future_covariates: {future_covariates}")
        series = observations
        future_covariates = xr.merge([future_covariates, extracted_500_850hpa])

        return future_covariates, series
    
    def data_prep_wind(self, loc, varname, extracted_500_850hpa):
        '''
        Generate input data for windspeed
        Including past & future covariates and target series
        '''
        # load input data for uwind
        predictions_climo_u, observations_u, mos_u = self.load_input_data(
            loc=loc,
            varname="sfc_zonal_wind"
            )
        # load input data for vwind
        predictions_climo_v, observations_v, mos_v = self.load_input_data(
            loc=loc,
            varname="sfc_merid_wind"
            )
        # load imputed observation for srad
        observations_srad = self.load_imputed_obs(loc, "mean_sfc_dw_sw_flux")

        # declare and generate the series and covariates
        if varname == "sfc_zonal_wind":
            past_covariates = xr.merge(
                [
                    observations_u, 
                    observations_srad
                ]
            )
            future_covariates = xr.merge(
                [
                    mos_u, 
                    predictions_climo_u
                ]
            )
            series = observations_u.sfc_zonal_wind.to_dataset()
        elif varname == "sfc_merid_wind":
            past_covariates = xr.merge(
                [
                    observations_v, 
                    observations_srad
                ]
            )
            future_covariates = xr.merge(
                [
                    mos_v, 
                    predictions_climo_v
                ]
            )
            series = observations_v.sfc_merid_wind.to_dataset()
        else:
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
            # transform uwind vwind back to windspeed for imputed observations
            series = np.sqrt(
                observations_u.sfc_zonal_wind**2 + observations_v.sfc_merid_wind**2
                ).to_dataset(name = "sfc_windspeed")
        
        future_covariates = xr.merge([future_covariates, extracted_500_850hpa])

        return future_covariates, series, past_covariates

    def define_normalizer(self):
        '''
        Define normalizer for target time series
        '''
        if self.varname in ["sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"]:
            self.normalizer = 1
        elif self.varname == "mean_sfc_dw_sw_flux":
            self.normalizer = 0.0006
        else:
            self.normalizer = 1
            _logger.warning(f"normalizer undefined for {self.varname}, set to 1")
            # raise NotImplementedError(f"normalizer not implemented for {self.varname}")
        _logger.info(f"normalizer: {self.normalizer}")
    
    def load_global_config(self):
        '''
        Load model config json
        '''
        # load model_config json file
        # if experiment is None:
        #     model_json_file = f"model_config_{varname}_multiseries_{model}.json"
        # else:
        #     model_json_file = f"model_config_{varname}_multiseries_{model}_{experiment}.json"
        # self.model_json_path = os.path.join(
        #                 self.model_config_dir,  model_json_file
        #                 )
        try:
            print(self.model_json_path)
            f = open(self.model_json_path)
            self.model_config_json = json.load(f)
            f.close()
            _logger.info(f"model_config loaded successfully from {self.model_json_path}")
        except:
            _logger.error(f"---------- !!! model_config loading failed!")

    def load_model(self, model, experiment):
        '''
        Load model from nowcast model directory
        '''
        # call model
        self.infer_model = Model(varname=self.varname, loc="multiseries", model=model, experiment=experiment)
        # use nowcast_model_dir as work_dir, e.g. ops_dir/data/model/nowcast/multiseries
        workd_dir = self.nowcast_model_dir
        # get model name from model_config json
        model_name = self.model_config_json["model_params"]['model_name']
        # checkpoint_dir, 
        # e.g. ops_dir/data/model/nowcast/multiseries/mean_sfc_dw_sw_flux_multiseries_tide_36hours
        checkpoint_dir = f"{workd_dir}/{model_name}"
        # checkpoint method for non-regression models
        model_file = glob.glob(f"{checkpoint_dir}/_model.pth.tar")
        # saved relative mpath "model_dir", for future use
        # e.g. data/model/nowcast/multiseries/mean_sfc_dw_sw_flux_multiseries_tide_36hours
        model_dir = self.model_config_json["mpath"]
        # new mpath model loading using ".load" method instead of ".load_from_checkpoint" method
        mpath = os.path.join(checkpoint_dir, "checkpoints", f"_model.pt")
        # check model existence
        if os.path.exists(mpath):
            # load trained model using ".load" method
            self.loaded_model = self.infer_model.model.load(mpath)
            _logger.info(f"loaded model from file {mpath}")
        elif len(model_file)>0:
            # load trained model using ".load_from_checkpoint" method
            self.infer_model.model.load_model(mpath=workd_dir, model_name=model_name)
            self.loaded_model = self.infer_model.model.fitted_model
            _logger.info(f"loaded trained model checkpoint {model_file[0]}")
        else:
            _logger.error(f"---------- !!! model checkpoint {checkpoint_dir} not found!")

    def load_past_covariates(self):
        '''
        Load past covariate data, only for solar
        by loading imputed data and corresponding scaler model
        '''
        # Define sample location to read the past covariate sites
        # Note: the past covariates are the same for all sites
        sample_loc = list(self.model_config_json["past_covariates"].keys())[0]
        # get past covariate variable name list using any sample site
        past_cov_vars = self.model_config_json["past_covariates"][sample_loc]
        # get past covariate scaler model name dictionary
        loc_list = [e.split("_")[0] for e in past_cov_vars]
        ddf_list = []
        for loc, past_varname in zip(loc_list, past_cov_vars):
            # read already imputed data
            obs_file = os.path.join(self.imputed_obs_data_dir, f'obs_{self.varname}_{loc}_imputed.csv')
            obs = pd.read_csv(obs_file, parse_dates=["time"])
            _logger.info(f'loaded imputed obs for past covariate at site {loc}')
            obs = obs.rename(
                columns={f'imputed_{self.varname.lower()}':past_varname}
                ).set_index("time")
            ddf_list.append(obs)
        past_covariates_ddf = pd.concat(ddf_list, axis=1)
        self.past_covariates_global = past_covariates_ddf.to_xarray()

    def get_site_info(self, loc):
        '''find site info given agent_no'''
        site_latitude = None
        site_longitude = None
        site_height = None
        # read site info
        if int(loc) in self.df_ls.index:
            site_latitude = self.df_ls.loc[int(loc), "LAT"]
            site_longitude = self.df_ls.loc[int(loc), "LONGT"]
            site_height = self.df_ls.loc[int(loc), "HEIGHT"]
            _logger.info(f"found location {loc} lat: {site_latitude}, lon: {site_longitude}")
        if site_latitude is None:
            raise Exception(f"---------- !!! {loc} coordinate not found! Please check land station path.")
        return site_latitude, site_longitude, site_height

    def extract_nwp_feature(self, loc, param):
        '''
        Extract spatial features from nzra/nzcsm data, interpolation, spatial mean, std and max
        Assuming nwp data has already been subset to the defined grid points
        '''
        extracted_nzcsm_path = pathlib.Path(f"{self.extracted_nzcsm_dir}/{loc}_{param}.nc")
        if extracted_nzcsm_path.exists():
            ds =  xr.open_dataset(extracted_nzcsm_path)
            if "pressure21" in ds.coords:
                # extract features for 500_850hPa parameters
                ts_all = []
                for press_val in ds["pressure21"].data:
                    pressure = str(press_val)[0:3]
                    subset = ds.sel(
                        pressure21 = press_val
                    )[param]
                    interped_name = param+'_'+loc
                    interped_at_site = ds.sel(pressure21 = press_val)[interped_name]
                    interped_at_site.name = interped_name+'_'+pressure
                    std_ = subset.std(['latitude','longitude'])
                    std_.name = param+'_spatialstd_'+pressure
                    mean_ = subset.mean(['latitude','longitude'])
                    mean_.name = param+'_spatialmean_'+pressure
                    max_ = subset.max(['latitude','longitude'])
                    max_.name = param+'_spatialmax_'+pressure

                    ts = xr.merge([interped_at_site, std_, mean_, max_])
                    ts_all.append(ts)
                    # print(ts)
                ts_out = xr.merge(ts_all, compat="override")
            else:
                # extract features for normal parameters
                site_latitude, site_longitude, site_height = self.get_site_info(loc)
                interped_at_site = ds.interp(latitude = site_latitude, longitude = site_longitude, method = 'linear')
                std_ = ds.std(['latitude','longitude']).rename({param: param+'_spatialstd'})
                mean_ = ds.mean(['latitude','longitude']).rename({param: param+'_spatialmean'})
                max_ = ds.max(['latitude','longitude']).rename({param: param+'_spatialmax'})
                ts_out = xr.merge([interped_at_site, std_, mean_, max_])
            extracted_features = interp_time_of_dataset(ts_out)
        else:
            _logger.info(f"---------- !!! {extracted_nzcsm_path} does not exist, "
                         f"pls check configuration and data integration!")
        return extracted_features

    def generate_prediction_results(
            self,
            pred, 
            y_scaler, 
            actual_scaled, 
            nwp_scaler, 
            nwp_scaled, 
            quantiles=[0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95], 
            normalizer=0.0006
        ):
        '''
        Generate quantile predictions
        de-normalized predictions
        '''
        actual = y_scaler.inverse_transform(actual_scaled)*normalizer
        # filter out zero valued actual for MAPE calculation
        actual_df = actual.pd_dataframe()
        actual_filtered = actual_df[actual_df[actual.columns[0]]>0]
        actual_ts = TimeSeries.from_dataframe(actual_filtered, freq='10T')
    #     mape_scores = []
        # get mean forecasts
        mean_forecast = pred.mean()
        # _logger.info(f"mean forecast: {mean_forecast}")
        mean_forecast = mean_forecast.with_columns_renamed(
            mean_forecast.columns[0], 
            mean_forecast.columns[0]+"_avg"
            )
        mean_forecast = y_scaler.inverse_transform(mean_forecast)*normalizer
        # filter out zero valued actual for MAPE calculation
        mean_forecast_df = mean_forecast.pd_dataframe()
        mean_forecast_filtered = mean_forecast_df[mean_forecast_df[mean_forecast.columns[0]]>0]
        mean_forecast_ts = TimeSeries.from_dataframe(mean_forecast_filtered, freq='10T')
        if len(quantiles)>0:
            # run quantile prediction
            q_pred_list = []
            for q in quantiles:
                ts_tpred_q = pred.quantile_timeseries(float(q))
                ts_pred_q = y_scaler.inverse_transform(ts_tpred_q)*normalizer
                q_pred_list.append(ts_pred_q)
            # concatenate all quantile predictions
            q_preds = concatenate(q_pred_list, axis=1)
        else:
            # for models with no likelihood parameter specified, i.e deterministic
            q_preds = pred
        # actual = actual.slice_intersect(q_preds)
        # handle forecasts
        forecasts = nwp_scaler.inverse_transform(nwp_scaled)
        forecasts = forecasts.slice_intersect(q_preds)
        # concatenate actual, predictions and forecasts
        results = concatenate(
            [mean_forecast, q_preds, forecasts], 
            axis=1, 
            ignore_static_covariates=True
            )
        # # generate metrics for benchmarking
        # metrics_scores = {}
        # for col in ["mos"]:
        #     if col in forecasts.columns:
        #         rmse_score = rmse(mean_forecast, forecasts[col], intersect=True)
        #         r2 = r2_score(mean_forecast, forecasts[col], intersect=True)
        #         mape_score = mape(mean_forecast, forecasts[col], intersect=True)
        #         metrics_scores["rmse_"+col] = rmse_score
        #         metrics_scores["r2_"+col] = r2
        #         metrics_scores["mape_"+col] = mape_score
        # return results, metrics_scores
        return results, None

    def run_inference(
        self,
        loc
        ):
        '''
        Run inference for solar or wind location
        :param: loc: agent_no
        - Read model config for scaler/nowcast model names
        - Read in data to prep for inference
        '''
        # 500_850hpa atmospheric circulation predictors
        param_full_list = ["std_lev_rh", "std_lev_temp", "std_lev_u_notB", "std_lev_v_notB", "std_lev_w"]
        future_cov_vars = self.model_config_json["future_covariates"][loc]
        past_cov_vars = self.model_config_json["past_covariates"][loc]
        parameters = []
        for p in param_full_list:
            for c in future_cov_vars:
                if p in c:
                    parameters.append(p)
                    break
        
        # perform feature extraction by parameter
        spatial_feats = []
        for param in parameters:
            try:
                extracted_features = self.extract_nwp_feature(
                    loc=loc, 
                    param=param
                    )
            except:
                raise Exception(f"---------- !!! {param} nc file not found for {loc}!")
            spatial_feats.append(extracted_features)
        extracted_500_850hpa = xr.merge(spatial_feats)

        # data preparation
        if self.varname == "mean_sfc_dw_sw_flux":
            future_covariates, series = self.data_prep_solar(
                loc=loc, 
                varname=self.varname,
                extracted_500_850hpa=extracted_500_850hpa
                )
            past_covariates = self.past_covariates_global
        elif self.varname in ["sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"]:
            future_covariates, series, past_covariates = self.data_prep_wind(
                loc=loc, 
                varname=self.varname,
                extracted_500_850hpa=extracted_500_850hpa
                )
        else:
            raise NotImplementedError(f"dataprep not implemented for {self.varname}")
        
        # make sure the time aligns for series and past covariates
        series, past_covariates = xr.align(
            series, 
            past_covariates
        )

        _logger.info(f"series start time: {series.time.values[0]}, "
                     f"end time: {series.time.values[-1]}")
        _logger.info(f"past_covariates start time: {past_covariates.time.values[0]}, "
                     f"end time: {past_covariates.time.values[-1]}")
        _logger.info(f"future_covariates start time: {future_covariates.time.values[0]}, "
                     f"end time: {future_covariates.time.values[-1]}")
        
        series_et = series.time.values[-1] # get last timestamp for obs
        future_st = future_covariates.time.values[0] # get first timestamp for future covariates
        input_len_hours = int(self.model_config_json["model_params"]["input_chunk_length"])/6
        try:
            # Gridpoints need to be an odd number. Check if it's odd.
            assert future_st <= series_et-pd.Timedelta(input_len_hours, 'H'), f"{future_st} must be \
            extended at least {input_len_hours:.2f}hours into the past for nowcasting to happen."

        except AssertionError as e:
            _logger.error(e)
            raise Exception(f"{future_st} must be extended at least "
                            f"{input_len_hours:.2f}hours into the past for nowcasting to happen.")

        # align future and past cov columns with recorded order
        self.X_test = convert_to_timeseries(future_covariates[future_cov_vars])
        self.z_test = convert_to_timeseries(past_covariates[past_cov_vars])
        y_test = series

        # temporary bug fix for pressure21 column which is a constant and 
        # always should be assigned to 50000
        # to remove this after model retraining and exclude pressure21 from future covariates
        if "pressure21" in self.X_test.columns:
            X_test_temp = self.X_test.pd_dataframe()
            X_test_temp["pressure21"] = 50000
            self.X_test = TimeSeries.from_dataframe(X_test_temp)

        # load scalers and transform input data
        lat, lon, height = self.get_site_info(loc)

        if loc in self.model_config_json["future_covariates_scaler"]:
            x_scaler_fname = self.model_config_json["future_covariates_scaler"][loc]
            X_scaler = load_scaler_model(os.path.join(self.scaler_model_dir, x_scaler_fname))
            self.X_test_scaled = X_scaler.transform(self.X_test)
            self.X_test_scaled = self.X_test_scaled.astype(np.float32)
        else:
            raise Exception(f"future covariate scaler model not found for {loc}")

        if loc in self.model_config_json["series_scaler"]:
            y_scaler_fname = self.model_config_json["series_scaler"][loc]
            y_scaler = load_scaler_model(os.path.join(self.scaler_model_dir, y_scaler_fname))
            y_test_scaled = y_scaler.transform(
                convert_to_timeseries(y_test).with_static_covariates(
                    pd.DataFrame(data={"lat": [lat], 'lon':[lon], 'height':[height]})
                )
            )
            y_test_scaled = y_test_scaled.astype(np.float32)
        else:
            raise Exception(f"target series scaler model not found for {loc}")
        
        if loc in self.model_config_json["past_covariates_scaler"]:
            z_scaler_fname = self.model_config_json["past_covariates_scaler"][loc]
            z_scaler = load_scaler_model(os.path.join(self.scaler_model_dir, z_scaler_fname))
            self.z_test_scaled = z_scaler.transform(self.z_test)
            self.z_test_scaled = self.z_test_scaled.astype(np.float32)
        else:
            raise Exception(f"past covariate scaler model not found for {loc}")
        
        if "likelihood" in self.infer_model.model.model_params:
            num_samples = 100
            quantiles = [0.05, 0.1, 0.25, 0.33, 0.5, 0.67, 0.75, 0.9, 0.95]
        else:
            num_samples = 1
            quantiles = []
        
        # run prediction
        pred = self.loaded_model.predict(
            n = self.model_config_json["model_params"]["output_chunk_length"],
            series = y_test_scaled,
            num_samples = num_samples,
            past_covariates = self.z_test_scaled,
            future_covariates = self.X_test_scaled,
            verbose = False,
           # num_loader_workers = 5
        )
        print(pred)

        # data correction: remove negative solar irradiation and winspeed
        # this is not applicable for other parameters
        if self.varname == "mean_sfc_dw_sw_flux" or self.varname == "sfc_windspeed":
            pred = pred.data_array()
            pred = xr.where(pred < 0 , 0, pred)
            pred = TimeSeries.from_xarray(pred)
            _logger.info(
                f"removed negative predictions for: {self.varname}, "
                f"to stick to physical laws"
            )

        results, metrics_scores = self.generate_prediction_results(
            pred = pred, 
            y_scaler = y_scaler, 
            actual_scaled = y_test_scaled, 
            nwp_scaler = X_scaler, 
            nwp_scaled = self.X_test_scaled,
            quantiles = quantiles,
            normalizer = self.normalizer
        )
        _logger.info(f"inference metrics: {metrics_scores}")
        results_file_path = os.path.join(self.output_dir, f"{self.varname}_{loc}_results.csv")
        save_prediction_results(
            results = results, 
            file_path = results_file_path
        )

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--varname', 
        type = str, 
        default = None,
        help = 'Name of the variable to impute on the historical timeseries'
        )
    parser.add_argument(
        '--ops_dir', 
        type = str, 
        default = None,
        help = 'main dir for data and model'
        )
    parser.add_argument(
        '--imputed_obs_data_dir', 
        type = str, 
        default = None,
        help = 'data directory containing imputed obs data'
        )
    parser.add_argument(
        '--extracted_nzcsm_dir', 
        type = str, 
        default = None,
        help = 'data directory containing extracted nzcsm data'
        )
    parser.add_argument(
        '--extracted_nzra_dir', 
        type = str, 
        default = None,
        help = 'data directory containing nzra data (this is optional as long as climo_model_dir is defined)'
        )
    parser.add_argument(
        '--climo_model_dir', 
        type = str, 
        default = None,
        help = 'model directory containing climatology models'
        )
    parser.add_argument(
        '--mos_model_dir', 
        type = str, 
        default = None,
        help = 'model directory containing mos models'
        )
    parser.add_argument(
        '--model_json_path', 
        type = str, 
        default = None,
        help = 'json path for model config json'
        )
    parser.add_argument(
        '--nowcast_model_dir', 
        type = str, 
        default = None,
        help = 'model directory containing nowcast model checkpoints'
        )
    parser.add_argument(
        '--scaler_model_dir', 
        type = str, 
        default = None,
        help = 'model directory containing scaler models, same directory as model config json'
        )
    parser.add_argument(
        '--ls_path', 
        type = str, 
        default = None,
        help = 'land station path for weather station info'
        )
    parser.add_argument(
        '--output_dir', 
        type = str, 
        default = None,
        help = 'output directory for results'
        )
    args, unknown = parser.parse_known_args()

    s_time = time.time()
    # load inference configurations
    lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent
    config_file = f"{lib_path}/config/inference.yaml"
    with open(config_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        f.close()
    
    if args.varname is None:
        varnames = ["mean_sfc_dw_sw_flux", "sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"]
    else:
        varnames = [args.varname]
    
    for varname in varnames:
        # perform inference
        if varname == "mean_sfc_dw_sw_flux":
            sites = config["solar_sites"]
        elif varname in ["sfc_windspeed", "sfc_zonal_wind", "sfc_merid_wind"]:
            sites = config["wind_sites"]
        else:
            _logger.error(f'{varname} not implemented, no imputation done.')
        
        infer = Inference(
            varname=varname, 
            ops_dir=args.ops_dir,
            imputed_obs_data_dir=args.imputed_obs_data_dir, 
            extracted_nzcsm_dir=args.extracted_nzcsm_dir,
            extracted_nzra_dir=args.extracted_nzra_dir,
            climo_model_dir=args.climo_model_dir,
            mos_model_dir=args.mos_model_dir,
            nowcast_model_dir=args.nowcast_model_dir,
            scaler_model_dir=args.scaler_model_dir,
            output_dir=args.output_dir,
            model_json_path=args.model_json_path,
            ls_path=args.ls_path
        )
        # load global configurations, model_config
        infer.load_global_config()
        # define normalizer
        infer.define_normalizer()
        # load model
        infer.load_model( 
            model=infer.model_config_json["model"], 
            experiment=infer.model_config_json["experiment"]
            )
        # generate global past covariate for solar site
        if varname == "mean_sfc_dw_sw_flux":
            infer.load_past_covariates()

        # loop by sites
        for loc in sites:
            try:
                infer.run_inference(
                    loc=str(loc)
                )
                _logger.info(f"************** %% "
                             f"{varname}: inference completed for {loc}.")
            except Exception as e:
                _logger.error(f'{varname} inference failed for {loc} '
                              f'error message: {e}', exc_info=True)
                continue
    
    _logger.info(f'all sites completed for inference in {time.time()-s_time} seconds')

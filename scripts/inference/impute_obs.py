import xarray as xr
import pandas as pd
import numpy as np
import json
import os
import glob
import logging
import sys
import argparse
import pathlib
import yaml
import time

from next_research.model.model import Model

logging.getLogger("pytorch_lightning.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning.accelerators.cuda").setLevel(logging.WARNING)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
_logger = logging.getLogger()

class ImputeObservation:
    '''
    perform imputation for the input files
    load imputation model 
    input file name format is csv
    input file names:
    e.g. 
    1905_20240102_000010.csv (contains past 3 days of data, e.g. 72hours, at time 20240102_000010)
    2006_20240102_000010.csv (contains past 3 days of data, e.g. 72hours, at time 20240102_000010)
    ...
    42975_20240102_000010.csv (contains past 3 days of data, e.g. 72hours, at time 20240102_000010)
    output file format is csv
    output file names:
    e.g.
    solar: obs_mean_sfc_dw_sw_flux_1905_imputed.csv
    wind: 
    - obs_sfc_merid_wind_1905_imputed.csv
    - obs_sfc_zonal_wind_1905_imputed.csv
    Note: turn obs_time_shift OFF for actual operation!!!
    '''
    def __init__(
            self, 
            varname, 
            ops_dir=None,
            weather_stn_data_dir=None, 
            imputed_obs_data_dir=None, 
            extracted_nzcsm_dir=None,
            extracted_nzra_dir=None,
            climo_model_dir=None,
            mos_model_dir=None,
            obs_time_shift=False,
            cycle_point_timestamp=None
            ):
        self.varname = varname
        self.config = {}
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent # next_research folder (code level)
        root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1] # root folder (for data)
        config_file = f"{lib_path}/config/inference.yaml"
        #  load data extract configurations
        with open(config_file) as f:
            self.config["data-config"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        if f"obs_name_{self.varname}" in self.config["data-config"].keys():
            self.obs_target =  self.config["data-config"][f"obs_name_{self.varname}"]
        # initialize paths
        self.ops_dir = ops_dir
        self.weather_stn_data_dir = weather_stn_data_dir
        self.imputed_obs_data_dir = imputed_obs_data_dir
        self.extracted_nzcsm_dir = extracted_nzcsm_dir
        self.extracted_nzra_dir = extracted_nzra_dir
        self.climo_model_dir = climo_model_dir
        self.mos_model_dir = mos_model_dir
        self.cycle_point_timestamp = cycle_point_timestamp
        # use paths from config instead if they are not defined in the inputs
        if ops_dir is None:
            self.ops_dir = self.config["data-config"]["ops_dir"]
        if weather_stn_data_dir is None:
            self.weather_stn_data_dir = self.config["data-config"]["weather_stn_data_dir"]
            self.weather_stn_data_dir = os.path.join(self.ops_dir, self.weather_stn_data_dir)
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
        
        self.obs_time_shift = obs_time_shift
        os.makedirs(self.imputed_obs_data_dir, exist_ok=True)

    def get_obs_file(self, loc):
        obs_file = glob.glob(f"{self.weather_stn_data_dir}/{loc}*.csv")
        if len(obs_file)>0:
            obs_file = obs_file[0]
        return obs_file
    
    def load_obs(self, loc, imputed = False):
        '''read observation data and convert to xarray'''
        variable = self.obs_target
        if imputed:
            # read already imputed data
            obs_file = os.path.join(self.imputed_obs_data_dir, f'obs_{self.varname}_{loc}_imputed.csv')
            obs = pd.read_csv(obs_file)
            _logger.info(f'Already imputed observation data shape {obs.shape} for site {loc}')
            obs = obs.rename(
                columns={f'imputed_{self.varname.lower()}':self.varname}
                ).set_index("time")
            obs = obs[self.varname].to_xarray().to_dataset()
        else:
            obs_file = self.get_obs_file(loc)
            obs = pd.read_csv(obs_file)
            obs.columns = [e.lower() for e in obs.columns]
            _logger.info(f'Raw observation data shape {obs.shape} for site {loc}')
            # Data transformation for wind
            if str(self.varname) in ['sfc_zonal_wind', 'sfc_merid_wind']:
                # Convert wind direction from degrees to radians
                obs['wind_direction_radians'] = np.radians(obs['mean_dir10'])

                # Calculate the zonal (u) and meridional (v) wind components
                obs['mean_u10'] = obs['mean_spd10'] * np.cos(obs['wind_direction_radians'])
                obs['mean_v10'] = obs['mean_spd10'] * np.sin(obs['wind_direction_radians'])

                # Drop the intermediate column if needed
                obs = obs.drop(columns=['wind_direction_radians'])

            obs = obs.rename(
                columns={"obs_date":"time", variable.lower():self.varname}
                ).set_index("time")
            obs = obs[self.varname].to_xarray().to_dataset()
            # we should delete this later after we fix the upstream data.
            
#             if self.obs_time_shift:
#                 obs = obs.shift(time = -(12*6))
#                 _logger.info(f'push data backward by 12 hours to match with utc time for site {loc}')
  
        obs = obs.assign_coords({'time':pd.to_datetime(obs['time'].values)})
        # Create a timeseries of the full date range. Sometimes there are missing time values in the obs dataset.
        if self.cycle_point_timestamp is None:
            try:
                cycle_point_timestamp = os.environ.get("CYLC_TASK_CYCLE_POINT")
                if "Z" in cycle_point_timestamp:
                    cycle_point_timestamp = cycle_point_timestamp.replace("Z", "")
                if len(cycle_point_timestamp) == 0:
                    obs_end_time = obs.time.values[-1]
                    _logger.info(f'obs end time uses latest obs timestamp: {obs_end_time}')
                else:
                    obs_end_time = pd.to_datetime(cycle_point_timestamp)
                    _logger.info(f'obs end time uses environment variable '
                                 f'CYLC_TASK_CYCLE_POINT: {obs_end_time}')
            except:
                obs_end_time = obs.time.values[-1]
                _logger.info(f'obs end time uses latest obs timestamp: {obs_end_time}')
        else:
            if "Z" in self.cycle_point_timestamp:
                self.cycle_point_timestamp = self.cycle_point_timestamp.replace("Z", "")
            obs_end_time = pd.to_datetime(self.cycle_point_timestamp)
            _logger.info(f'obs end time uses input: {obs_end_time}')

        full_time_series = xr.Dataset({'time':pd.date_range(obs.time.values[0], obs_end_time, freq = '10T')})
        # Join back on the observational dataset. This will make it such that there will be nans for all missing data.
        site_observations = xr.merge([full_time_series, obs], join="left")
        if self.varname == 'mean_sfc_dw_sw_flux':
            site_observations = site_observations/0.0006
        site_observations.attrs['NaN_count'] = site_observations[self.varname].isnull().sum().values
        site_observations.attrs['file_source'] = obs_file
        self.site_observations = site_observations

    def impute_data(self, loc):
        '''
        :param: loc: agent_no
        path example: /data/observation/1905_20240101_000000.csv, 1905 is the agent_no and 20240101_000000 is the data time
        '''
        _logger.info(f'Imputation starts for {self.varname} for site {loc}')
        try:
            self.load_obs(loc)
        except IndexError as e:
            _logger.error(f'---------- !!! No observations for site {loc}. Skipping. '
                            f'It is recommended to remove this dataset.')
            next
        # Extract the data from the NZRA if it does not exist already
        if not os.path.exists(self.extracted_nzcsm_dir):
            _logger.error(f'---------- !!! Extracted NZCSM directory {self.extracted_nzcsm_dir} '
                            f'not found. Imputation stopped.')
            raise FileNotFoundError('Extracted NZCSM directory not found.')
        
        # Check if imputed obs file already exists
        obs_file = os.path.join(self.imputed_obs_data_dir, f'obs_{self.varname}_{loc}_imputed.csv')
        # if os.path.exists(obs_file):
        #     next
        # else:
        # Perform data imputation
        # instantiate models
        model_nwp = Model(varname = self.varname, loc = loc, model = 'nwp')
        model_climo =  Model(varname = self.varname, loc = loc, model = 'climatology')
        model_mos = Model(varname = self.varname, loc = loc, model = 'mos')

        # fit them 
        model_climo.model.fit(
            climo_model_dir = self.climo_model_dir,
            extracted_nzra_dir = self.extracted_nzra_dir
        )
        #set latest forecast to True to get NWP data, together with a nzcsm directory
        model_nwp.model.fit(
            latest_forecast=True, 
            extracted_nzcsm_dir=self.extracted_nzcsm_dir
            )

        # Get a dataaraay of the site observations.
        observations = self.site_observations
        _logger.info(f'site obs data ready in xarray for {loc} '
                        f'obs data size: {len(observations["time"])}')
        # Generate predictors for imputation. Predictors are climatology, and NZRA.
        print(f'OBSERVATIONS:\n{observations}')
        predictions_climo = model_climo.model.predict(observations)
        _logger.info(f'climo data ready in xarray for {loc} '
                        f'climo data size: {len(predictions_climo["time"])}')
        # Get nwp extracted data
        predictions_nwp = model_nwp.model.predict(observations)
        _logger.info(f'nwp extracted data ready in xarray for {loc} '
                        f'nwp data size: {len(predictions_nwp["time"])}')

        # Align the time dimensions of these
        predictions_climo, predictions_nwp = xr.align(predictions_climo, predictions_nwp)
        if len(predictions_climo["time"])>0:
            _logger.info(f'climatology size after time alignment {len(predictions_climo["time"])}')
        else:
            _logger.error(f'obs and nwp time misaligned, imputation will fail')

        try:
            X = xr.merge([predictions_climo, predictions_nwp])
            # note: climatology is done using NZRA, NWP uses NZCSM in real-time
            mos_model_name = f"{self.varname}_{loc}_mos-xgboost.json"
            mos_mpath = os.path.join(self.mos_model_dir, str(loc), mos_model_name)
            model_mos.model.load_model(
                mpath=mos_mpath
            )
            # imputed results saved to imputed_obs_data_dir / f'obs_{varname}_{loc}_imputed.csv' 
            # imputed obs == mos
            # observation data are used to calculate nans
            model_mos.model.impute_obs(
                obs=observations, 
                X=X, 
                save=True, 
                imputed_obs_data_dir=self.imputed_obs_data_dir
                )
            _logger.info(f'Imputation succedded for {loc}')
        except Exception as e:
            _logger.error(f'---------- !!! Imputation failed for {loc}.'
                            f'error message: {e}', exc_info=True)


if __name__ == '__main__':
    # Read in CLI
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
        '--weather_stn_data_dir', 
        type = str, 
        default = None,
        help = 'data directory containing raw weather station data'
        )
    parser.add_argument(
        '--imputed_obs_data_dir', 
        type = str, 
        default = None,
        help = 'data directory to store imputed obs data'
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
        '--obs_time_shift', 
        type = bool, 
        default = False,
        help = 'whether to correct obs time, minus 12hrs'
        )
    parser.add_argument(
        '--cycle_point_timestamp', 
        type = str, 
        default = "20180408T1310Z",
        help = 'CYLC_TASK_CYCLE_POINT, e.g. 20180408T1310Z'
        )
    args, unknown = parser.parse_known_args()
    varname = args.varname

    s_time = time.time()

    # load inference configurations
    lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent
    config_file = f"{lib_path}/config/inference.yaml"
    with open(config_file) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        f.close()
    
    if args.varname is None:
        varnames = ["mean_sfc_dw_sw_flux", "sfc_zonal_wind", "sfc_merid_wind"]
    else:
        varnames = [args.varname]
    
    for varname in varnames:
        if varname == "mean_sfc_dw_sw_flux":
            sites = config["solar_sites"]
        elif varname in ["sfc_zonal_wind", "sfc_merid_wind"]:
            sites = config["wind_sites"]
        else:
            _logger.error(f'{varname} not implemented, no imputation done.')

        # perform data imputation
        impute = ImputeObservation(
            varname=varname, 
            ops_dir=args.ops_dir,
            weather_stn_data_dir=args.weather_stn_data_dir, 
            imputed_obs_data_dir=args.imputed_obs_data_dir, 
            extracted_nzcsm_dir=args.extracted_nzcsm_dir,
            extracted_nzra_dir=args.extracted_nzra_dir,
            climo_model_dir=args.climo_model_dir,
            mos_model_dir=args.mos_model_dir,
            obs_time_shift=args.obs_time_shift,
            cycle_point_timestamp=args.cycle_point_timestamp
        )
        # loop by sites
        for loc in sites:
            try:
                impute.impute_data(loc)
            except Exception as e:
                _logger.error(f'{varname} imputation failed for {loc} '
                              f'error message: {e}', exc_info=True)
                continue
    
    _logger.info(f'all imputation completed in {time.time()-s_time} seconds')

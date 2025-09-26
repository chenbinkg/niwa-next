import xarray as xr
import numpy as np
import pandas as pd
import dask.dataframe as dd
import argparse
import os
import glob
import yaml
import pathlib
import re
import sys
import warnings
from dask.distributed import Client
from dask import delayed, compute
from calendar import monthrange
from datetime import timedelta
from sklearn.decomposition import TruncatedSVD

from next_research.utils.data_procesing import interp_time_of_dataset
warnings.filterwarnings("ignore")

class NextData:
    '''Data Extraction for NZRA with given weather station agent_no'''
    def __init__(self, varname, loc, nzra_extract_method="site"):
        self.varname = varname
        self.loc = loc
        self.config = {}
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent
        # root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1]
        data_extract_config_file = f"{lib_path}/config/data_extract.yaml"
        #  load data extract configurations
        with open(data_extract_config_file) as f:
            self.config["data-config"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        root_path = self.config["data-config"]["root_path"]
        self.ls_path = os.path.join(root_path, self.config["data-config"]["ls_path"])
        self.nzra_dir = self.config["data-config"][f"nzra_dir_{self.varname}"]
        self.extract_varname = self.config["data-config"][f"extract_varname_{self.varname}"]
        self.nzra_files = np.sort(glob.glob(f"{self.nzra_dir}/*.nc"))
        self.weather_stn_data_dir = os.path.join(root_path, self.config["data-config"]["weather_stn_data_dir"])
        # not all variables have corresponding observation
        if f"obs_name_{self.varname}" in self.config["data-config"].keys():
            self.obs_target =  self.config["data-config"][f"obs_name_{self.varname}"]
        self.obs_file = self.get_obs_file()
        self.extracted_data_dir = os.path.join(root_path, self.config["data-config"]["extracted_data_dir"])
        self.nzra_extract_method = nzra_extract_method
        if self.nzra_extract_method == "svd":
            self.extracted_nzra_path = os.path.join(self.extracted_data_dir,
                                            f"{self.extract_varname}.csv")
        else:
            self.extracted_nzra_path = os.path.join(self.extracted_data_dir,
                                                    f"{self.loc}_{self.extract_varname}.nc"
                                                    )

        self.dashboard_address = self.config["data-config"]["dashboard_address"]
        self.imputed_obs_data_dir = os.path.join(root_path, self.config["data-config"]["imputed_obs_data_dir"])
        self.himawari_dir = self.config["data-config"]["himawari_dir"]
        self.himawari_bands = self.config["data-config"]["himawari_bands"]
        # return himawari folders in sorted format YYYYMM, 
        # e.g. '/nesi/project/niwa00004/meyerstj/data/himawari/regridded/201701/
        self.himawari_folders = np.sort(glob.glob(f"{self.himawari_dir}/*"))
        # self.himawari_files = np.sort(glob.glob(f"{self.himawari_dir}/**/*.nc", recursive=True))
        self.extracted_himawari_dir = os.path.join(root_path, self.config["data-config"]["extracted_himawari_dir"])
        # self.extracted_himawari_path = pathlib.Path(f"{self.extracted_himawari_dir}/{self.himawari_band}.csv")
    
    def get_site_info(self):
        '''find site info given agent_no'''
        site_latitude = None
        site_longitude = None
        site_height = None
        df_ls = pd.read_csv(self.ls_path, index_col="AGENT_NO")
        if int(self.loc) in df_ls.index:
            site_latitude = df_ls.loc[int(self.loc), "LAT"]
            site_longitude = df_ls.loc[int(self.loc), "LONGT"]
            site_height = df_ls.loc[int(self.loc), "HEIGHT"]
            print(f"found location {self.loc} lat: {site_latitude}, lon: {site_longitude}")
        if site_latitude is None:
            raise Exception(f"{self.loc} coordinate not found! Please check land station path.")
        return site_latitude, site_longitude, site_height

    def extract_nzra_feature(self):
        '''
        Extract features from nzra data, interpolation, spatial mean, std and max
        The features can be used for modelling later
        '''
        site_latitude, site_longitude, site_height = self.get_site_info()
        if os.path.exists(self.extracted_nzra_path):
            ds =  xr.open_dataset(self.extracted_nzra_path)
            if "pressure21" in ds.coords:
                ts_all = []
                for press_val in ds["pressure21"].data:
                    pressure = str(press_val)[0:3]
                    subset = ds.sel(
                        pressure21 = press_val
                    )[self.varname]
                    interped_name = self.varname+'_'+self.loc
                    interped_at_site = ds.sel(pressure21 = press_val)[interped_name]
                    interped_at_site.name = interped_name+'_'+pressure
                    std_ = subset.std(['latitude','longitude'])
                    std_.name = self.varname+'_spatialstd_'+pressure
                    mean_ = subset.mean(['latitude','longitude'])
                    mean_.name = self.varname+'_spatialmean_'+pressure
                    max_ = subset.max(['latitude','longitude'])
                    max_.name = self.varname+'_spatialmax_'+pressure

                    ts = xr.merge([interped_at_site, std_, mean_, max_])
                    ts_all.append(ts)
                    # print(ts)
                ts_out = xr.merge(ts_all, compat="override")

            else:
                interped_at_site = ds.interp(latitude = site_latitude, longitude = site_longitude, method = 'linear')
                std_ = ds.std(['latitude','longitude']).rename({self.varname: self.varname+'_spatialstd'})
                mean_ = ds.mean(['latitude','longitude']).rename({self.varname: self.varname+'_spatialmean'})
                max_ = ds.max(['latitude','longitude']).rename({self.varname: self.varname+'_spatialmax'})
                ts_out = xr.merge([interped_at_site, std_, mean_, max_])
            self.extracted_features = interp_time_of_dataset(ts_out)
        return ts_out
 
    def run_extraction(self, site_latitude, site_longitude, gridpoints = 11):
        '''parallel compute for variable extraction'''

        def preprocesser(
                ds, 
                varname = self.extract_varname, 
                site_latitude = site_latitude, 
                site_longitude = site_longitude, 
                gridpoints = gridpoints
                ):

            """
            Preprocess time series data from a NZRA netCDF file.
            Args:
                ds: the netCDF file of the NZRA
                varname (str): Name of the variable in the NetCDF file.
                site_latitude (float): Latitude of the site.
                site_longitude (float): Longitude of the site.
                gridpoints (int, optional): Number of grid points in the subset. Default is 41.
                
            Returns:
                xr.Dataset: Preprocessed time series data.
            """
            try:
                # Gridpoints need to be an odd number. Check if it's odd.
                assert gridpoints % 2 == 1, f"{gridpoints} will not work because \
                it is not an odd number. Choose an odd number."

            except AssertionError as e:
                print(e)
                return
            
            # Extracting only the specified variable
            ds = ds[varname].to_dataset()

            max_lat, min_lat = ds.latitude.values[0], ds.latitude.values[-1]
            max_lon, min_lon = ds.latitude.values[-1], ds.latitude.values[0]

            # if site_latitude < min_lat or site_latitude > max_lat or site_longitude < min_lon or site_longitude > max_lon:
            #     raise AttributeError('This site sits outside fo the NZRA') 

            # Get nearest neighbor value and linearly interpolated value at the site
            nn_at_site = ds.interp(latitude=site_latitude, longitude=site_longitude, method='nearest')


            # Get lat/lon at the nearest neighbor site.
            grid_point_latitude = nn_at_site.latitude.values
            grid_point_longitude = nn_at_site.longitude.values

            # Get the largest latitude and longitude grid spacing
            lat_spacing = np.sort(np.unique(ds.latitude.values[1:] - ds.latitude.values[:-1]))[-1]
            lon_spacing = np.sort(np.unique(ds.longitude.values[1:] - ds.longitude.values[:-1]))[-1]

            # Create a subset around the site
            subset = ds.sel(
                latitude=slice(
                    grid_point_latitude - (gridpoints / 2) * lat_spacing, 
                    grid_point_latitude + (gridpoints / 2) * lat_spacing
                    ),
                longitude=slice(
                    grid_point_longitude - (gridpoints / 2) * lon_spacing, 
                    grid_point_longitude + (gridpoints / 2) * lon_spacing
                    )
            )

            # Check if the subset shape matches the expected shape
            shape_of_subset = subset[varname].shape 

            time_length = len(ds.time.values)
            
            if "pressure21" in ds.coords:
                pressure_length = ds["pressure21"].data.size
                expected_shape_of_subset = (time_length, pressure_length, gridpoints, gridpoints)
            else:
                expected_shape_of_subset = (time_length, gridpoints, gridpoints)

            assert shape_of_subset == expected_shape_of_subset, f"The expected \
            shape of {expected_shape_of_subset} does not match the subset shape of {shape_of_subset}"
        
            interped_at_site = ds.interp(
                latitude=site_latitude, longitude=site_longitude, method="linear"
                ).rename({varname:varname+f'_{self.loc}'})
            
            ts = xr.merge([subset, interped_at_site])

            # Add attributes to the dataset.
            ts.attrs['site_latitude'] = site_latitude
            ts.attrs['site_longitude'] = site_longitude
            ts.attrs['gridpoints'] = gridpoints 
            ts.attrs['subset_size'] = 1.5 * gridpoints
            ts.attrs['agent_no'] = self.loc
            
            # return the processed data

            return ts
        
        # Running open_mfdataset in parallel is much faster than concatenating files in memory. 
        print('Reading in data and computing... can take 30 min.')

        # Make sure the dataset doesn't already exists or is open:

        # We subset the NZRA files to after 20130305.
        date_cutoff = "2013030500"
        for i, file_name in enumerate(self.nzra_files):
            if date_cutoff in file_name:
                break
        else:
            i = 0
            print(f"cutoff string {date_cutoff} not found")
#             raise AttributeError('string not found')

        ts_nzra = xr.open_mfdataset(
            self.nzra_files[i:],
            preprocess = preprocesser,
            parallel = True
        ).compute().drop_duplicates('time')
        # save to folder for data imputation
        print('saving')
        ts_nzra.to_netcdf(self.extracted_nzra_path)

        return ts_nzra

    def run_extraction_svd(self, svd_n_components=100):
        '''
        extract svd for NZRA data with time dimension
        '''
        def svd_extract(file):
            # extract svd components for all bands, return list of svd for each band
            # e.g. [[b01_sv1, b01_sv2, ...],[b02_sv1, b02_sv2, ...],[b03_sv1, b03_sv2, ...]]
            ds = xr.open_dataset(file)
            sv_list = {}

            try:
                for dt in ds["time"].values:
                    subset = ds.sel(time=dt)[self.extract_varname].to_dataset()
                    arr = subset[self.extract_varname].values
                    arr = np.nan_to_num(arr, nan=0.0)
                    svd = TruncatedSVD(n_components=svd_n_components, n_iter=7, random_state=42)
                    svd.fit(arr)
                    sv = svd.singular_values_
                    # sv = sv.reshape(1, len(sv))
                    sv_list[dt] = sv
            except Exception as e:
                print(f'svd extraction error for {file}, continue')
            return sv_list
        
        # perform extraction job for all nc files under the folder
        processing_list = []
        # We subset the NZRA files to after 20130305.
        date_cutoff = "2013030500"
        for i, file_name in enumerate(self.nzra_files):
            if date_cutoff in file_name:
                break
        else:
            i = 0
            print(f"cutoff string {date_cutoff} not found")
        
        for file in self.nzra_files[i:]:
            processing_list.append(delayed(svd_extract)(file))

        processed_data = compute(processing_list)
        data = processed_data[0]
        sv_names = [f"sv{j}" for j in range(0, svd_n_components)]

        result = {}
        for d in data:
            result.update(d)

        ts = pd.DataFrame.from_dict(
            data=result, 
            orient='index',
            columns=sv_names
            )
        ts.index.name = "time"

        extracted_data_path = os.path.join(self.extracted_data_dir,
                                            f"{self.extract_varname}.csv")
        ts.to_csv(extracted_data_path)
        print(f'saved to csv: {extracted_data_path}')
    
    def extract_nzra(self, extract_method):
        '''
        invoke dask client for parallel processing
        input: loc, as the agent_no for extract location
        output: None, save the data to destination directory

        :param extract_method: accepts local or svd
        '''
        site_latitude, site_longitude, site_height = self.get_site_info()

        client = Client(
            n_workers=25, 
            threads_per_worker=1, 
            processes=True, 
            dashboard_address=self.dashboard_address
            )
        
        print(f'Monitor dask client: {client.dashboard_link}')
        
        try:
            if extract_method == "local":
                self.run_extraction(site_latitude, site_longitude)
            else:
                self.run_extraction_svd()
        except AttributeError as e:
            print(e)
        try:
            client.close()
        except Exception as e:
            print(e)
        return 
        
    def load_nzra(self, extracted_nzra_dir=None):
        '''
        load nzra extracted data either through input dir or config dir
        '''
        if extracted_nzra_dir is not None:
            if self.nzra_extract_method == "svd":
                extracted_nzra_path = os.path.join(
                    extracted_nzra_dir, 
                    f"{self.extract_varname}.csv"
                )
            else:
                extracted_nzra_path = os.path.join(
                    extracted_nzra_dir, 
                    f"{self.loc}_{self.extract_varname}.nc"
                )

        else:
            extracted_nzra_path = self.extracted_nzra_path

        if os.path.exists(extracted_nzra_path):
            if self.nzra_extract_method == "svd":
                extracted_nzra = pd.read_csv(extracted_nzra_path)
                extracted_nzra["time"] = pd.to_datetime(extracted_nzra["time"])
                extracted_nzra = extracted_nzra.set_index("time")
                extracted_nzra = extracted_nzra.to_xarray()
            else:
                extracted_nzra =  xr.open_dataset(extracted_nzra_path)
            self.extracted_nzra = interp_time_of_dataset(extracted_nzra)
            self.extracted_nzra.attrs['file_source'] = str(extracted_nzra_path)

        else:
            raise FileNotFoundError('Extracted NZRA is not available for this site and location. Extract it first.')

    def get_obs_file(self):
        obs_file = glob.glob(f"{self.weather_stn_data_dir}/{self.loc}*.csv")
        if len(obs_file)>0:
            obs_file = obs_file[0]
        return obs_file

    def load_obs(self, time_shift = True, imputed = False):
        '''read observation data and convert to xarray'''
        
        variable = self.obs_target
        if imputed:
            self.obs_file = os.path.join(self.imputed_obs_data_dir, f"obs_{self.varname}_{self.loc}_imputed.csv")
            obs = pd.read_csv(self.obs_file)
            obs = obs.rename(
                columns={f'imputed_{self.extract_varname.lower()}':self.extract_varname}
                ).set_index("time")
            obs = obs[self.extract_varname].to_xarray().to_dataset()
        else: 
            obs = pd.read_csv(self.obs_file)

            if str(self.varname) in ['sfc_zonal_wind', 'sfc_merid_wind']:
                # Convert wind direction from degrees to radians
                obs['wind_direction_radians'] = np.radians(obs['mean_dir10'])

                # Calculate the zonal (u) and meridional (v) wind components
                obs['mean_u10'] = obs['mean_spd10'] * np.cos(obs['wind_direction_radians'])
                obs['mean_v10'] = obs['mean_spd10'] * np.sin(obs['wind_direction_radians'])

                # Drop the intermediate column if needed
                obs = obs.drop(columns=['wind_direction_radians'])

            obs = obs.rename(
                columns={"obs_date":"time", variable.lower():self.extract_varname}
                ).set_index("time")
            obs = obs[self.extract_varname].to_xarray().to_dataset()
            # we should delete this later after we fix the upstream data.
            if time_shift:
                obs = obs.shift(time = -(12*6))
  
        obs = obs.assign_coords({'time':pd.to_datetime(obs['time'].values)})
        # Create a timeseries of the full date range. Sometimes there are missing time values in the obs dataset.
        full_time_series = xr.Dataset({'time':pd.date_range(obs.time.values[0], obs.time.values[-1], freq = '10T')})
        # Join back on the observational dataset. This will make it such that there will be nans for all missing data.
        site_observations = xr.merge([full_time_series, obs])
        if self.varname == 'mean_sfc_dw_sw_flux':
            site_observations = site_observations/0.0006
        site_observations.attrs['NaN_count'] = site_observations[self.varname].isnull().sum().values
        site_observations.attrs['file_source'] = self.obs_file
        self.site_observations = site_observations

    def generate_past_covariates_from_obs(self):

        client = Client(
            n_workers=5, 
            threads_per_worker=1, 
            processes=True, 
            dashboard_address=self.dashboard_address,
            local_directory = '/nesi/nobackup/niwa03661/chenb/'
        )
        print(f'Monitor dask client: {client.dashboard_link}')
        csvs = pathlib.Path(self.imputed_obs_data_dir).glob(f'*{self.varname}*')
        csv_list = [str(csv) for csv in csvs if self.loc not in str(csv)]
        
        if len(csv_list) == 0:
            raise AttributeError(f'There are no imputed observations. This is what is in the imputed_obs directory:\n {str(csvs)}')
        ddf_list = [
            dd.read_csv(
                csv, usecols=['time', f'imputed_{self.varname}'], parse_dates=['time']
                ).set_index('time').rename(
                    columns = {f'imputed_{self.varname}':csv.split("_")[-2]+f"_{self.varname}_imputed" }
                    ) for i, csv in enumerate(csv_list)
                    ]

        # Use map_partitions to apply the custom function and assign IDs
        past_covariates_ddf = dd.concat(ddf_list, axis=1, interleave_partitions=True)

        # Compute the result in parallel
        past_covariates = past_covariates_ddf.compute().to_xarray()
        client.close()
        return past_covariates
    
    def run_himawari_extraction(self, extract_method, svd_n_components=100):
        '''
        parallel compute for satellite band feature extraction

        :param extract_method: accepts svd or local
        '''
        excl_files = ["/nesi/project/niwa00004/meyerstj/data/himawari/regridded/201705/AHI_L1B_201705282150_NZCSM.nc"]
        def svd_extract(file):
            # extract svd components for all bands, return list of svd for each band
            # e.g. [[b01_sv1, b01_sv2, ...],[b02_sv1, b02_sv2, ...],[b03_sv1, b03_sv2, ...]]
            ds = xr.open_dataset(file)
            sv_list = []
            for band in self.himawari_bands:
                try:
                    arr = ds[band].values
                    svd = TruncatedSVD(n_components=svd_n_components, n_iter=7, random_state=42)
                    svd.fit(arr)
                    sv = svd.singular_values_
                    sv = sv.reshape(1, len(sv))
                    sv_list.append(sv)
                except Exception as e:
                    print(f'svd extraction error at band {band} for {file}, continue')
                    continue
            return sv_list
        
        def local_extract(file, site_latitude, site_longitude, gridpoints=23):
            # extract local spatial features for all bands
            ds = xr.open_dataset(file)
            ts_list = []
            for band in self.himawari_bands:
                dsb = ds[band].to_dataset()
                # Get nearest neighbor value and linearly interpolated value at the site
                nn_at_site = dsb.interp(latitude=site_latitude, longitude=site_longitude, method='nearest')

                # Get lat/lon at the nearest neighbor site.
                grid_point_latitude = nn_at_site.latitude.values
                grid_point_longitude = nn_at_site.longitude.values

                # Get the largest latitude and longitude grid spacing
                lat_spacing = np.sort(np.unique(dsb.latitude.values[1:] - dsb.latitude.values[:-1]))[-1]
                lon_spacing = np.sort(np.unique(dsb.longitude.values[1:] - dsb.longitude.values[:-1]))[-1]

                # Create a subset around the site
                subset = dsb.sel(
                    latitude=slice(
                        grid_point_latitude - (gridpoints / 2) * lat_spacing, 
                        grid_point_latitude + (gridpoints / 2) * lat_spacing
                        ),
                    longitude=slice(
                        grid_point_longitude - (gridpoints / 2) * lon_spacing, 
                        grid_point_longitude + (gridpoints / 2) * lon_spacing
                        )
                )
                interped_at_site = dsb.interp(latitude = site_latitude, longitude = site_longitude, method = 'linear')
                std_ = subset.std(['latitude','longitude']).rename({band: band+'_spatialstd'})
                mean_ = subset.mean(['latitude','longitude']).rename({band: band+'_spatialmean'})
                max_ = subset.max(['latitude','longitude']).rename({band: band+'_spatialmax'})
                ts_out = xr.merge([interped_at_site, std_, mean_, max_])
                time_da = pd.to_datetime(file.split("_NZCSM")[0].split("_")[-1])+timedelta(minutes=10)
                ts_out = ts_out.expand_dims(time=[time_da])
                ts_list.append(ts_out)
            return xr.merge(ts_list)
        
        # get site info
        site_latitude, site_longitude, site_height = self.get_site_info()
        # process by folder
        # e.g. '/nesi/project/niwa00004/meyerstj/data/himawari/regridded/201701'
        for i, folder in enumerate(self.himawari_folders):
            print(f'processing himawari folder: {folder}')
            folder_name = folder.split("/")[-1] # folder_name in YYYYMM, e.g. 201701
            # save to file for extracted features
            extract_folder = os.path.join(self.extracted_himawari_dir, folder_name)
            os.makedirs(extract_folder, exist_ok=True)
            # extract using svd method, stored as csv
            if extract_method == "svd":
                # check existence of already extracted files
                extracted_files = glob.glob(f"{extract_folder}/*.csv")
                if len(extracted_files)>0:
                    df = pd.read_csv(extracted_files[0])
                    days_data = pd.date_range(df["time"].min(), df["time"].max(), freq='D').size
                    days_actual = monthrange(int(folder_name[0:4]), int(folder_name[-2:]))[1]
                    # check if extracted data is complete by matching with calender day
                    if days_data == days_actual:
                        print(f"{days_data} == {days_actual}, matched, extraction skipped")
                        continue
                # perform extraction job for all nc files under the folder
                processing_list = []
                himawari_files = np.sort(glob.glob(f"{folder}/*.nc", recursive=True))
                himawari_files_sel = []
                for file in himawari_files:
                    # # check if all bands to extract are inside data variables
                    # data = xr.open_dataset(file)
                    # data_vars = list(data.keys())
                    # missing_bands = [e for e in self.himawari_bands if e not in data_vars]
                    if file not in excl_files:
                    # if len(missing_bands) == 0:
                        processing_list.append(delayed(svd_extract)(file))
                        himawari_files_sel.append(file)
                    # else:
                    #     print(f"missing {missing_bands} bands for file {file}")
                processed_data = compute(processing_list)
                print(f'saving to csv: {extract_folder}')
                # Increment by 10min for satellite scanning time
                dt_list = [pd.to_datetime(e.split("_NZCSM")[0].split("_")[-1])+timedelta(minutes=10) for e in himawari_files_sel]
                data = processed_data[0]
                for i, band in enumerate(self.himawari_bands):
                    sv_names = [f"{band}_sv{j}" for j in range(0, svd_n_components)]
                    data_band = [e[i] for e in data] #extract band in order from list of list
                    ts_himawari = pd.DataFrame(
                        index=dt_list, 
                        data=np.concatenate(data_band, axis=0), 
                        columns=sv_names
                        )
                    ts_himawari.index.name = "time"
                    extracted_himawari_path = os.path.join(extract_folder,
                                                        f"{band}.csv")
                    ts_himawari.to_csv(extracted_himawari_path)
                    print(f'extracted {band} to {extracted_himawari_path}')
            # extract using local method, stored as netcdf
            elif extract_method == "local":
                # check existence of already extracted files {self.loc}_{self.extract_varname}.nc"
                extracted_files = glob.glob(f"{extract_folder}/{self.loc}.nc")
                if len(extracted_files)>0:
                    ds = xr.open_dataset(extracted_files[0])
                    # check if dataset is empty, if empty -> no time key, will extract all raw data under the folder
                    if "time" in ds.keys():
                        # not empty -> check if full month data extracted
                        days_data = pd.date_range(
                            ds["time"].min().values, 
                            ds["time"].max().values, 
                            freq='D').size
                        days_actual = monthrange(int(folder_name[0:4]), int(folder_name[-2:]))[1]
                        # check if extracted data is complete by matching with calender day
                        if days_data == days_actual:
                            print(f"{days_data} == {days_actual}, matched, extraction skipped")
                            continue
                    try:
                        os.remove(extracted_files[0])
                    except OSError:
                        pass
                # perform extraction job for all nc files under the folder
                processing_list = []
                himawari_files = np.sort(glob.glob(f"{folder}/*.nc", recursive=True))
                himawari_files_sel = []
                for file in himawari_files:
                    if file not in excl_files:
                        processing_list.append(delayed(local_extract)(file, site_latitude, site_longitude))
                        himawari_files_sel.append(file)
                processed_data = compute(processing_list)
                print(f'saving to nc: {extract_folder}')
                data = processed_data[0]
                ts_himawari = xr.merge(data)
                ts_himawari.to_netcdf(f"{extract_folder}/{self.loc}.nc")
            if i == len(self.himawari_folders)-1:
                sys.exit()

    
    def extract_himawari(self, extract_method):
        '''invoke dask client for parallel processing
        input: loc, as the agent_no for extract location
        input: extract_method, either svd or local
        output: None, save the data to destination directory'''

        client = Client(
            n_workers=25, 
            threads_per_worker=1, 
            processes=True, 
            dashboard_address=self.dashboard_address
            )
        
        print(f'Monitor dask client: {client.dashboard_link}')
        try:
            self.run_himawari_extraction(extract_method)
        except AttributeError as e:
            print(e)
        try:
            client.close()
        except Exception as e:
            print(e)
        return 
    
    def load_himawari(self, extract_method, himawari_bands, svd_n_components=100):
        '''
        load extracted himawari data from csv file
        merge different bands into an xarray
        '''
        hima_data_list = []
        if extract_method == "svd":
            for band in himawari_bands:
                extracted_himawari_path = glob.glob(f"{self.extracted_himawari_dir}/*/{band}.csv")
                try:
                    df_list = []
                    for file in extracted_himawari_path:
                        df = pd.read_csv(file)
                        df = df.set_index("time")
                        sv_names = [f"{band}_sv{j}" for j in range(0, svd_n_components)]
                        sv_names = [e for e in sv_names if e in df.columns]
                        df_list.append(df[sv_names])
                    df_all = pd.concat(df_list, axis=0)
                    hima_data = df_all.to_xarray()
                    hima_data_list.append(hima_data)
                except Exception as e:
                    print(f"read himawari {band} failed!!! Exception: {e}")
                    continue
        elif extract_method == "local":
            extracted_himawari_path = glob.glob(f"{self.extracted_himawari_dir}/*/{self.loc}.nc")
            for file in extracted_himawari_path:
                ds = xr.open_dataset(file)
                ds_vars = []
                for ds_var in list(ds.keys()):
                    for band in himawari_bands:
                        if band in ds_var:
                            ds_vars.append(ds_var)
                hima_data_list.append(ds[ds_vars])

        if len(hima_data_list)>0:
            hima = xr.merge(hima_data_list)
            hima = hima.assign_coords({'time':pd.to_datetime(hima['time'].values)})
            # Create a timeseries of the full date range. Sometimes there are missing time values in the obs dataset.
            full_time_series = xr.Dataset({'time':pd.date_range(hima.time.values[0], hima.time.values[-1], freq = '10T')})
            # Join back on the observational dataset. This will make it such that there will be nans for all missing data.
            self.hima_data = xr.merge([full_time_series, hima])
            self.hima_data.attrs['file_source'] = self.extracted_himawari_dir
            # Filter himawari svd, replace anomalous images with nan
            if extract_method == "svd":
                df_svd = self.hima_data.to_dataframe()
                filter_lcl = {"B09_sv0":360000}
                filter_ucl = {"B09_sv1":15000}
                for sv_name, lcl in filter_lcl.items():
                    if sv_name in df_svd.columns:
                        idx = df_svd[df_svd[sv_name]<lcl].index
                        if idx.size>0:
                            df_svd.loc[idx, :] = np.nan
                            print(f"replaced {idx.size} svd values with NaN based on {sv_name} lcl anomalies")
                for sv_name, ucl in filter_ucl.items():
                    if sv_name in df_svd.columns:
                        idx = df_svd[df_svd[sv_name]>ucl].index
                        if idx.size>0:
                            df_svd.loc[idx, :] = np.nan
                            print(f"replaced {idx.size} svd values with NaN based on {sv_name} ucl anomalies")
                self.hima_data = df_svd.to_xarray()
            # Filter local himawari bands, replace 0 with nan
            if extract_method == "local":
                df_local = self.hima_data.to_dataframe()
                filter_bands = ["B09", "B13"]
                for band in filter_bands:
                    if band in df_local.columns:
                        idx = df_local[df_local[band]==0].index
                        band_feats = [e for e in df_local.columns if band in e]
                        df_local.loc[idx, band_feats] = np.nan
                        print(f"replaced {idx.size} 0 values with NaN for {band}")
                self.hima_data = df_local[ds_vars].to_xarray()
        else:
            self.hima_data = None
            



if __name__ == '__main__':
    '''
    extract NZRA data and/or Himawari data
    '''
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-loc",
        type=str,
        help="Which agent number to extract for"
    )

    parser.add_argument(
        "-varname",
        type=str,
        help="Which variable to extract"
    )
    parser.add_argument(
        "-dataset",
        type=str,
        help="Which dataet to extract, accepts nzra and himawari"
    )
    parser.add_argument(
        "-extract_method",
        type=str,
        help="extraction method for himawari, supports svd and local"
    )
    args, unknown = parser.parse_known_args()
    loc = args.loc
    varname = args.varname
    nxt = NextData(varname=args.varname, loc=args.loc)
    if args.dataset == "nzra":
        nxt.extract_nzra(args.extract_method)
    elif args.dataset == "himawari":
        nxt.extract_himawari(args.extract_method)
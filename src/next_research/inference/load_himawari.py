import os
import numpy as np
import xarray as xr
import pathlib
import yaml
import logging
import sys
import glob
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from dask.distributed import Client
from dask import delayed, compute

logging.getLogger("pytorch_lightning.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning.accelerators.cuda").setLevel(logging.WARNING)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
_logger = logging.getLogger()

class LoadHimawari:
    '''
    Load postprocessed Himawari data
    A cylc workflow will generate himawari postprocessed data
    extracted file path "{extracted_himawari_dir}/AHI_L1B_{YYYYMMDDhhmm}_NZCSM.nc"
    typical extracted_himawari_dir is like /next/work/cycle/202420T1300/extracted_himawari/AHI_L1B_201701010000_NZCSM.nc
    '''
    def __init__(self, extracted_himawari_dir=None):
        self.config = {}
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent  # next_research folder (code level)
        root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1] # root folder (for data)
        data_extract_config_file = f"{lib_path}/config/inference.yaml"
        #  load data extract configurations
        with open(data_extract_config_file) as f:
            self.config["data-config"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        self.extracted_himawari_dir = extracted_himawari_dir
        # read from config if input is undefined
        if self.extracted_himawari_dir is None:
            self.extracted_himawari_dir = self.config["data-config"]["extracted_himawari_dir"]
        # single band as of now
        self.himawari_bands = self.config["data-config"]["himawari_bands"]
        self.himawari_files = np.sort(glob.glob(f"{self.extracted_himawari_dir}/**/*.nc", recursive=True))
        # self.extracted_himawari_path = pathlib.Path(f"{self.extracted_himawari_dir}/{self.himawari_band}.csv")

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
        else:
            self.hima_data = None
import os
import numpy as np
import xarray as xr
import pathlib
import yaml
import logging
import sys
import pandas as pd
from next_research.utils.data_procesing import interp_time_of_dataset

logging.getLogger("pytorch_lightning.utilities.rank_zero").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning.accelerators.cuda").setLevel(logging.WARNING)
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
_logger = logging.getLogger()

class LoadNZCSM:
    '''
    Load extracted NZCSM data for data imputation and mos generation
    NZCSM extraction will be done by Tristan
    extracted file path "{extracted_nzcsm_dir}/{loc}_{extract_varname}.nc"
    typical extracted_nzcsm_dir is like /next/work/cycle/202420T1300/extracted_nzcsm/
    '''
    def __init__(self, extracted_nzcsm_dir=None):
        self.config = {}
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parent  # next_research folder (code level)
        root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1] # root folder (for data)
        data_extract_config_file = f"{lib_path}/config/inference.yaml"
        #  load data extract configurations
        with open(data_extract_config_file) as f:
            self.config["data-config"] = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        self.extracted_nzcsm_dir = extracted_nzcsm_dir
        if self.extracted_nzcsm_dir is None:
            self.extracted_nzcsm_dir = self.config["data-config"]["extracted_nzcsm_dir"]

    
    def load_nzcsm(self, loc, extract_varname):
        '''
        Load NZCSM data by location and variable
        '''
        self.extracted_nzcsm_path = pathlib.Path(f"{self.extracted_nzcsm_dir}/{loc}_{extract_varname}.nc")
        if self.extracted_nzcsm_path.exists():
            extracted_nzcsm =  xr.open_dataset(self.extracted_nzcsm_path)
            _logger.info(f"loaded nzcsm data {self.extracted_nzcsm_path}")
            self.extracted_nzcsm = interp_time_of_dataset(extracted_nzcsm)
            _logger.info(f"time interpolation done for nzcsm data {self.extracted_nzcsm_path}")
            self.extracted_nzcsm.attrs['file_source'] = str(self.extracted_nzcsm_path)
        else:
            raise FileNotFoundError(
                'Extracted NZCSM is not available for this site and location. Extract it first.'
                )
    


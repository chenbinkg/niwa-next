import os
import xarray as xr
import pandas as pd

class GetObservation:
    '''
    retrieve observation data for all needed sites
    data in the form of csv
    raw column names: agent_no, obs_date, mean_dir10, mean_spd10, mean_temp10, mean_relhum10, rainfall10
    file name format
    e.g. 
    1905_20240102_000010.csv (contains past 144 timestep data, e.g. 24hours, at time 20240102_000010)
    1905_20240102_000020.csv (contains past 144 timestep data, e.g. 24hours, at time 20240102_000020)
    '''
    def __init__ (self, loc):
        self.loc = loc
    
    def get_data(self):
        pass

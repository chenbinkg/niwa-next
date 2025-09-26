import pandas as pd
import xarray as xr
import numpy as np
import darts
import pathlib
import os
import yaml

from next_research.data_processing.next_data import NextData

class Climatology:
    def __init__(self,loc, varname):
        lib_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[1]
        # self.root_path = pathlib.Path(os.path.dirname(os.path.realpath(__file__))).parents[2]
        self.varname = varname
        self.loc = loc
        self.nextdata = NextData(varname = self.varname, loc = self.loc)
        config_file = lib_path / "config/climo.yaml"
        with open(config_file) as f:
            self.config = yaml.load(f, Loader=yaml.FullLoader)
            f.close()
        self.root_path = self.config["root_path"]
        self.model_folder = os.path.join(self.root_path, self.config["model_folder"])

    def fit(self, climo_model_dir=None, extracted_nzra_dir=None):
        '''
        fit climatology model or read from netcdf file for fitted model
        '''
        if climo_model_dir is not None:
            # get climo data from input folder
            model_folder = climo_model_dir
        else:
            # get climo data from config folder
            model_folder = self.model_folder

        self.climo_model_path = pathlib.Path(f"{model_folder}/{self.loc}_{self.varname}.nc")
        if self.climo_model_path.exists():
            self.fitted_model = xr.open_dataset(self.climo_model_path)
            print(f'Load Climatology Model from {self.climo_model_path}')
        else:
            # building climatology model requires nzra data
            print(f'Building Climatology Model for {self.varname}')
            try:
                self.nextdata.extracted_nzra
            except AttributeError as e:
                print('Compiling NZRA data')

                self.nextdata.load_nzra(
                    extracted_nzra_dir=extracted_nzra_dir
                )
            
            cutoff_slice = slice('2013-03-05', None) # There is missing NZRA data prior to this. We can fix this later.
            subset = self.nextdata.extracted_nzra[f'{self.varname}_{self.loc}'].sel(time = cutoff_slice)

            # Generate a month and hour grouper. A bit of a manual thing here....
            hours = subset['time'].dt.hour.values
            hours = [str(h).zfill(2) for h in hours]
            month = subset['time'].dt.month.values
            month = [str(m).zfill(2) for m in month]
            month_hour = xr.DataArray(
                data = np.char.add(np.char.add(month, '_'),hours),
                name='month_hour',
                dims='time',
                coords = {'time': subset.time.values})
            # merge this with the orignal dataset. This will give us a time series of "month_hour" and the value from the NZRA
            ds = xr.merge([month_hour, subset])
            ds['month_hour'] = ds['month_hour'].astype(object)

            # Here we do the climo type. Solar radiation is clear-sky, so its a max.
            if self.varname == 'mean_sfc_dw_sw_flux':
                df_climo = ds[[f'{self.varname}_{self.loc}', 'month_hour']].to_dataframe().groupby('month_hour').max()
            else:
                df_climo = ds[[f'{self.varname}_{self.loc}', 'month_hour']].to_dataframe().groupby('month_hour').mean()

            climo_model = df_climo.to_xarray()
            print('Climatology model built.')
            os.makedirs(model_folder, exist_ok=True)
            climo_model.to_netcdf(self.climo_model_path)
            print(f'save climo model to {self.climo_model_path}')
            self.fitted_model = climo_model

    def predict(self, X_test):

        if type(X_test) == xr.core.dataset.Dataset:
            if 'time' not in list(X_test.coords):
                raise AttributeError('time must be a dimension of the xarray dataset.')
            start_time = pd.to_datetime(X_test.time.values[0])
            end_time = pd.to_datetime(X_test.time.values[-1])
        elif type(X_test) == pd.core.frame.DataFrame:
            if X_test.index.name != 'time':
                raise AttributeError('time must be the index of the pandas dataframe')
            start_time = pd.to_datetime(X_test.index.values[0])
            end_time = pd.to_datetime(X_test.index.values[-1])
        elif type(X_test) == darts.timeseries.TimeSeries:
            X_test = X_test.data_array()
            start_time = pd.to_datetime(X_test.time.values[0])
            end_time = pd.to_datetime(X_test.time.values[-1])
        
        date_rng = pd.date_range(start=start_time, end=end_time, freq='10T')

        fitted_model = self.fitted_model.to_dataframe()

        date_rng = pd.date_range(start=start_time, end=end_time, freq='10T')

        preds = pd.DataFrame({'time': date_rng}).set_index('time')

        # Extract month_hour from the index in a vectorized way
        preds['month_hour'] = preds.index.strftime('%m_%H')

        # Use the month_hour values to look up climatological values in the fitted_model DataFrame
        preds['climatology'] = fitted_model[f'{self.varname}_{self.loc}'].reindex(preds['month_hour']).values

        preds = preds['climatology'].to_xarray().to_dataset()
        preds.attrs['model'] = 'climatology (hour of day, month of year) from NZRA'

        return preds

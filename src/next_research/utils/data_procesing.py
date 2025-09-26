import pandas as pd
import xarray as xr
from darts.timeseries import TimeSeries
from darts.utils import missing_values
import numpy as np


def interp_time_of_dataset(ds, freq="10T", method="linear"):
    '''
    datetime freq interpolation for xarray dataset
    '''

    full_ts = pd.date_range(ds.time.values[0], ds.time.values[-1], freq=freq)
    try:
        ds_out = ds.interp(time=full_ts, method=method)
    except pd.errors.InvalidIndexError as e:
        print(f'there could be some duplicate time values. attempting to remove.')
        ds_out = ds.drop_duplicates('time').interp(time=full_ts, method=method)
    return ds_out

def convert_to_timeseries(d):
    '''
    Returns a darts timeseries that works for the darts ml models.
    By default, the timeseries does NOT fill any missing values. This is so that 
    the user needs to make sure that there is no missing values in the timeseries.
    We do not want to use the default method in this package. 
    '''

    if d is not None:
        if type(d) != TimeSeries:
                if type(d) == xr.core.dataset.Dataset or type(d) == xr.core.dataarray.DataArray:
                    return TimeSeries.from_dataframe(d.to_dataframe(), freq = '10T')
                elif type(d) == pd.core.frame.DataFrame:
                    return TimeSeries.from_dataframe(d, freq = '10T')
        else:
            return d
    else:
        return None
    
def convert_to_dataframe(d):
    if type(d) != pd.core.frame.DataFrame:
            if type(d) == xr.core.dataset.Dataset:
                return d.to_dataframe()
            elif type(d) == darts.timeseries.TimeSeries:
                return d.data_array().to_dataframe()
    else:
        return d
    
def train_test_split_xarray(X, y, test_size=0.2, random_state=None):
    """
    Copies the "test_train_split" in the Scikitlearn library but as a function for xarray datasets. 
    Split two xarray datasets into training and testing sets.

    Parameters:
    - X (xarray.Dataset or xarray.DataArray): The input data.
    - y (xarray.Dataset or xarray.DataArray): The target data.
    - test_size (float): The proportion of the data to include in the test split.
    - random_state (int or None): Random seed for reproducibility.

    Returns:
    - X_train, X_test, y_train, y_test (xarray.Dataset or xarray.DataArray): Split datasets.
    """

    # Check if random_state is provided and set the random seed
    if random_state is not None:
        np.random.seed(random_state)

    # Check if the input datasets have the same length along the first dimension
    if list(X.dims)[0] != list(y.dims)[0]:
        raise ValueError("Input datasets must have the same length along the first dimension.")

    # Determine the number of samples and the size of the test set
    n_samples = len(X.time.values)
    test_samples = int(n_samples * (1-test_size))
    
    # Create a random permutation of indices for splitting
    indices = np.random.permutation(n_samples)

    # # Split the indices into training and testing sets
    # test_indices = indices[:test_samples]
    # train_indices = indices[test_samples:]

    # Select data based on the computed indices
    X_train = X.isel({'time': slice(0, test_samples)})
    X_test = X.isel({'time': slice(test_samples+90, None)})
    y_train = y.isel({'time': slice(0, test_samples)})
    y_test = y.isel({'time': slice(test_samples+90, None)})

    return X_train, X_test, y_train, y_test
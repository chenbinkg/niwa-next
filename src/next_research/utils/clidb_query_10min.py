import os
import yaml
import sys
import logging
import typing as T
import numpy as np
import pandas as pd
import xarray as xr
import oracledb
import paramiko
from pathlib import Path
from collections import defaultdict
from sqlalchemy import create_engine, text
from utils.filename_time_format import time_str_convert
# import zarr
# fix using python-oracledb package with SQLAlchemy
# see https://levelup.gitconnected.com/using-python-oracledb-1-0-with-sqlalchemy-pandas-django-and-flask-5d84e910cb19  # NOQA
oracledb.version = "8.3.0"
sys.modules["cx_Oracle"] = oracledb


def sql_general(agents: list, varnames: list, startdate: str, enddate: str, table_name: str) -> str:
    """create an SQL request to retrive temp/wind/rh/sunshine/radiation from CliDB"""
    varnames_str = ",".join(varnames)

    if len(agents) > 1:
        agents = str(tuple(agents))
    else:
        agents = str(tuple(agents)).replace(",", "")

    return f"""
        select
            agent_no as agent_no,
            to_char(obs_date+12/24,'yyyy-mm-dd HH24:MI:SS') as obs_date,
            {varnames_str}
        from {table_name}
        where
            agent_no in {agents}
            and obs_date >= to_date('{startdate}','yyyymmdd HH24:MI:SS')-12/24
            and obs_date < to_date('{enddate}','yyyymmdd HH24:MI:SS')+12/24
        """

def extract_clidb(
        output_fname: Path,
        start_time: str = "20220101 00:00:00",
        end_time: str = "20220101 01:00:00",
        host: str = "clidb.niwa.local",
        port: int = 1521,
        name: str = "clidb",
        agents: str = "18183,17067",
):
    """Extract and convert weather station data from CliDB, as daily values

    Daily min/max temperatures are computed to match VCSN conventions.

    ClidDB credentials (username and password) must be provided as environment
    variables, for example using::

      export CLIDB_USERNAME=xxxxxx
      export CLIDB_PASSWORD=xxxxxx

    before running your script.

    Note that retrieving wind speed also triggers retrieval of temperature range,
    which is needed for VCSN ANUSPLIN calculations.

    :param output_fname: zarr.zip file to save extracted data
    :param start_date: starting date of observation data (NZST)
    :param end_date: end date of observation data (NZST)
    :param target_vars: variables to retrieve
    :param host: CliDB address
    :param port: CliDB port
    :param name: CliDB service name
    :raises FileExistsError: output file already exists
    """
    logger = logging.getLogger(__name__)

    #     if output_fname.exists():
    #         raise FileExistsError(f"ERROR: Output file '{output_fname}' already exists.")

    logger.info("connecting to CliDB")
    try:
        clidb_username = os.environ["CLIDB_USERNAME"]
        clidb_password = os.environ["CLIDB_PASSWORD"]
    except KeyError as err:
        logger.error(f"Missing environment variable '{err.args[0]}'")
        sys.exit(1)

    db = create_engine(
        f"oracle://{clidb_username}:{clidb_password}@",
        connect_args={"host": host, "port": port, "service_name": name},
    )
    agent_nos = agents.split(",")
    table_name = "TEN_MIN"
    varnames = ['MEAN_DIR10','MEAN_SPD10','MEAN_TEMP10','MEAN_RELHUM10','RAINFALL10','RAD_GLOBAL10']
    with db.begin() as conn:
        for agent_no in agent_nos:
            sql = sql_general([agent_no], varnames, start_time, end_time, table_name)  # generate sql
            df = pd.read_sql_query(sql, conn)  # read land station table
            df.to_csv(os.path.join(output_fname, f"{agent_no}_{time_str_convert(start_time, end_time)}.csv"))

    logger.info("CliDB data extraction finished")

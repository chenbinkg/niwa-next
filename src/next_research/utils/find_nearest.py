import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import pandas as pd
import numpy as np
import geopy.distance
import yaml

LS_FILENAME = "/nesi/project/niwa03661/renewables/next/next_research/data/lookup/LAND_STATION_IND.csv"

def calc_geo_distance(coords_1: tuple, coords_2s: list):
    '''Calculate geolocation distances in kilometers from one given coordinate'''
    dist = []
    for coords_2 in coords_2s:
        dist.append(geopy.distance.geodesic(coords_1, coords_2).km)
    return dist

def find_adj_station(agent_no: str, candidate_agents: list, radius=None, adj_count=6) -> list:
    '''Find adj stations based on a given station agent_no,
    returns list of agent_no for adjacent stations including the station itself,
    Make sure the station passed in is an auto station'''
#     agent_no = 1905 #31620
    df_ls = pd.read_csv(LS_FILENAME)
    df_ls["COORDS"] = list(zip(df_ls["LAT"], df_ls["LONGT"])) # Create coordinate column
    coords_1 = df_ls[df_ls["AGENT_NO"]==int(agent_no)]["COORDS"].values[0]
    coord_name = df_ls[df_ls["AGENT_NO"]==int(agent_no)]["NAME"].values[0]

    df = df_ls[df_ls["AGENT_NO"].isin(candidate_agents)]
    coords_2s = df["COORDS"].tolist()
    coords_names = df["NAME"].values
    coords_agents = df["AGENT_NO"].values
    dist = calc_geo_distance(coords_1, coords_2s) # Calculate distances
    adj_index = []
    if adj_count is not None:
        adj_index = np.argpartition(np.array(dist), adj_count)[:adj_count] # Get nearest station indexes
    if radius is not None:
        adj_index = np.where(np.array(dist)<=radius)[0]
    adj_names = list(coords_names[adj_index])
    adj_dist = list(np.array(dist)[adj_index])
    adj_agents = list(coords_agents[adj_index])
    sorted_adj_dist, sorted_adj_names = zip(*sorted(zip(adj_dist, adj_names)))
    _, sorted_adj_agents = zip(*sorted(zip(adj_dist, adj_agents)))
    _, sorted_adj_index = zip(*sorted(zip(adj_dist, adj_index)))
    
    print(f"station: {coord_name}, adjcent stations:")
    for i, idx in enumerate(sorted_adj_index):
        print(f"{sorted_adj_names[i]} : {round(sorted_adj_dist[i], 2)}km")
    print("adj agent_no: ", sorted_adj_agents)
    return list(sorted_adj_agents)
    
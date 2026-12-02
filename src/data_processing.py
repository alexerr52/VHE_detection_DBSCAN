import os
import numpy as np 
import pandas as pd
import scipy.special
from astropy.io import fits
from astropy.coordinates import SkyCoord, match_coordinates_sky
from astropy import units as u
from scipy.stats import poisson
from sklearn.metrics.pairwise import haversine_distances

def load_photons_data(filepath, **kwargs):
    
    if not (os.path.exists(filepath) and os.path.isfile(filepath)):
        raise FileNotFoundError(f"File not found or unavailable: {filepath}")
    
    sep = ',' if filepath.lower().endswith('.csv') else r'\s+'  # .csv is comma-separated, .dat is whitespace-separated
    df = pd.read_csv(filepath, sep=sep)
    N_dots = df.shape[0]
    data = np.zeros((N_dots, 5)) # working array
    data[:, 0] = np.radians((df['l'].values + 180) % 360 - 180) #converting in radians and in (-180, 180) formatпоб for simplification of calculations with haversine_distances
    data[:, 1] = np.radians(df['b'].values) # also in radians
    data[:, 2] = df['Energy'].values
    data[:, 3] = df['time'].values
    data[:, 4] = df['conv_type'].values
    return data

def load_Fermi_calatogs(filepath, **kwargs):
    if not (os.path.exists(filepath) and os.path.isfile(filepath)):
        raise FileNotFoundError(f"File not found or unavailable: {filepath}")
        
    with fits.open(filepath) as hdul:
        data_catalogs = hdul[1].data
        hdul.close()
    coords = SkyCoord(l=data_catalogs['GLON']*u.degree, b=data_catalogs['GLAT']*u.degree, frame='galactic')
    return data_catalogs, coords

def load_TevCAT(filepath, **kwargs):
    if not (os.path.exists(filepath) and os.path.isfile(filepath)):
        raise FileNotFoundError(f"File not found or unavailable: {filepath}")
        
    data_cat = pd.read_csv(filepath)
    coords = SkyCoord(l=data_cat['l, deg'].values*u.degree, b=data_cat['b, deg'].values*u.degree, frame = 'galactic')
    return data_cat, coords

def data_cut_by_latitude(data, lat_cut, lat_range='out', lat_col=1): #lat_cut in degrees
    lat_cut_rad = np.radians(lat_cut)
    abs_latitudes = np.abs(data[:, 1])
    if lat_range == 'out': # |b| > lat_cut
        mask = abs_latitudes > lat_cut_rad
    elif lat_range == 'in':  # |b| <= lat_cut
        mask = abs_latitudes <= lat_cut_rad
    else:
        raise ValueError("lat_range must be 'in' or 'out'")
    return data[mask]
    

def Sky_area(lat_cut, lat_range):
   S_out = (180/np.pi)**2 * 4*np.pi*(1-np.sin(np.radians(lat_cut))) #area of region in sq. degrees
   S_in = (180/np.pi)**2 * 4*np.pi*(np.sin(np.radians(lat_cut)))
   if lat_range == 'out':
       return S_out
   elif lat_range == 'in':  
       return S_in
   else:
       raise ValueError("lat_range must be 'in' or 'out'")    


def choose_clustering_parameters(data, eps, area): #eps and area in deg ang sq deg
    while True:
        print('Enter initial K value:')
        K = int(input())
        N_dots = data.shape[0]
        backgroung = N_dots / area
        P_glob = (area / (np.pi * np.rad2deg(eps)**2)) * poisson.pmf(K, (backgroung * np.pi * np.rad2deg(eps)**2))
        
        print(f'Global probability is {P_glob:.3g}. Is it OK? Print "YES" or "NO" ')
        ans = input().strip().upper() 
        
        if ans == "YES":
            print("\nSelected clustering parameters:")
            print(f"  K (cluster count)      : {K}")
            print(f"  P_glob (global prob)  : {P_glob:.6g}\n")
            return K, P_glob  
        elif ans == "NO":
            print("Try another K value...")
            continue  
        else:
            print('Please enter only "YES" or "NO"')


def choose_clustering_parameters_for_trans(data, eps, area, time_init, time_full): #eps and area in deg ang sq deg
    while True:
        print('Enter initial K value:')
        K = int(input())
        N_dots = data.shape[0]
        backgroung = N_dots / area
        P_glob = (area / (np.pi * np.rad2deg(eps)**2)) * poisson.pmf(K, ((time_init/time_full) * backgroung * np.pi * np.rad2deg(eps)**2))
        
        print(f'Global probability is {P_glob:.3g}. Is it OK? Print "YES" or "NO" ')
        ans = input().strip().upper() 
        
        if ans == "YES":
            print("\nSelected transienting parameters:")
            print(f"  K (cluster count)      : {K}")
            print(f"  P_glob (global prob)  : {P_glob:.6g}\n")
            return K, P_glob  
        elif ans == "NO":
            print("Try another K value...")
            continue  
        else:
            print('Please enter only "YES" or "NO"')
                          
    
def correlation_with_catalogs(coords_skycoord, catalog_coords, num_of_neighbour):
    number_of_cls = len(coords_skycoord)
    idx = np.zeros((number_of_cls, num_of_neighbour), dtype=int)
    sep = np.zeros((number_of_cls, num_of_neighbour)) #separation between center of cls and its neighbour
    for i in range(num_of_neighbour):
        x, y, _ = match_coordinates_sky(coords_skycoord, catalog_coords, nthneighbor=i+1)
        idx[:,i] = x
        sep[:,i] = y

    return idx, sep


# function for delete data points around cataloged sources
def background_data(data, calatog_of_sources, cut):  # initial data, catalog of existing sources (3FHL in our case), distance around source (in deg)
    coords = data[:, [1, 0]] 
    hav_matrix = np.rad2deg(haversine_distances(np.deg2rad(calatog_of_sources), coords)) 
    idx = np.where(hav_matrix < cut)[1] #photons indices, which located near cataloged sources
    data_clear = np.delete(data, idx, axis=0) # delete this indices
    return data_clear




 













    
    
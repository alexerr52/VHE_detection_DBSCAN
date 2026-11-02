import numpy as np
from sklearn.metrics.pairwise import haversine_distances
import networkx as nx
from scipy.stats import poisson
from classes import Transient



def find_transients(data: np.ndarray, deg_crit: float, days_crit: float, K: int):

    seconds_in_day = 86400
    
    # Извлечение координат и временных меток
    coords = data[:, [1, 0]]
    timestamps = data[:, 3]
    
    # Разности во времени
    time_differences = np.abs(timestamps[:, np.newaxis] - timestamps)
    time_mask = time_differences < days_crit * seconds_in_day
    
    # Пространственные расстояния
    haversine_matrix = haversine_distances(coords)
    distance_mask = haversine_matrix < np.deg2rad(deg_crit)
    
    # Итоговая маска (исключая диагональ)
    final_mask = distance_mask & time_mask
    np.fill_diagonal(final_mask, False) # its graph, we wiil found cliques in there
    
    G = nx.from_numpy_array(final_mask)
    cliques = list(nx.find_cliques(G))
    cliques = [c for c in cliques if len(c) >= K]
    group_data = [data[c] for c in cliques]

    number_of_trans = len(group_data)

    trans = [None] * number_of_trans
    for i in range(number_of_trans):
       trans_data = group_data[i].copy()
       longitudes_deg = np.rad2deg(trans_data[:, 0])
       if np.ptp(longitudes_deg) > 180: #checking for boundary cluster (near to l=180 deg)
           longitudes_deg = np.mod(longitudes_deg + 360, 360)
           trans_data[:, 0] = np.deg2rad(longitudes_deg)
       trans[i] = Transient(trans_data)

        
    return trans



def validation_transients(trans, data_clear, area_of_sky, time_full, blim, llim, bcut): #array of objects of the Cluster class, background data points, boundaries of local region of estimating background
    val_info = np.zeros((len(trans), 5)) #array with main information: K, background, p_loc, p_glob
    for i in range(len(trans)):
        coords_cluster = trans[i].get_coords()
        K = trans[i].get_n_counts()
        val_info[i,0] = K
        center_of_cluster = (trans[i].get_center()).reshape(1,-1) #additional np.array([]) for using in haversine_distances
        #hav_matrix_of_cluster = np.rad2deg(haversine_distances(coords_cluster, center_of_cluster)) #this strange reshape give us result in [.., ...] format
        rho_max = trans[i].get_rho_max()
        
        #rho_max = np.max(hav_matrix_of_cluster) # the most distant photon from center
        duration = trans[i].get_duration()
        val_info[i,1] = duration
        b_avg = np.rad2deg(trans[i].get_center()[0])  # latitude of center
        l_avg = np.rad2deg(trans[i].get_center()[1]) % 360 # longitude of center
        l_diff = np.abs(np.rad2deg(data_clear[:, 0]) - l_avg) # longitude difference 
        if np.abs(b_avg) > (blim + bcut): 
            b_diff = np.abs(np.rad2deg(data_clear[:, 1]) - b_avg) # latitude difference
            mask = (b_diff <= blim/2) & ((l_diff <= llim/2) | (l_diff >= 360 - llim/2)) 
            n_counts = np.count_nonzero(mask) # total number of photons in this 10x10 square
            area = np.deg2rad(llim) * (np.abs(np.sin(np.deg2rad(b_avg+blim/2)) - np.sin(np.deg2rad(b_avg-blim/2)))) * (180/np.pi)**2 #np.abs because in southern hemisphere (sin(b_avg+b_lim) - sin(b_avg-b_lim)) < 0
            background = n_counts / area
            val_info[i,2] = background
            prob_loc = poisson.pmf(K, np.pi * rho_max**2 * background*(duration/time_full)) 
            val_info[i,3] = prob_loc
            prob_glob = prob_loc * (area_of_sky / (np.pi * rho_max**2)) # with bonferroni correction
            val_info[i,4] = prob_glob
            continue
        if np.abs(b_avg) < (blim + bcut):
            area = np.deg2rad(llim) * (np.sin(np.deg2rad((bcut+blim)))-np.sin(np.deg2rad(bcut))) * (180/np.pi)**2
            if b_avg > 0:
                mask = ((np.rad2deg((data_clear[:, 1])) > bcut) & (np.rad2deg((data_clear[:, 1])) < (bcut+blim))) & ((l_diff <= llim/2) | (l_diff >= 360 - llim/2))
                n_counts = np.count_nonzero(mask)
                background = n_counts/area
                val_info[i,2] = background
                prob_loc = poisson.pmf(K, np.pi * rho_max**2 * background * (duration/time_full))  
                val_info[i,3] = prob_loc
                prob_glob = prob_loc * (area_of_sky / (np.pi * rho_max**2))
                val_info[i,4] = prob_glob
            if b_avg < 0:
                mask = ((np.rad2deg((data_clear[:, 1])) < -bcut) & (np.rad2deg((data_clear[:, 1])) > -(bcut+blim))) & ((l_diff <= llim/2) | (l_diff >= 360 - llim/2))
                n_counts = np.count_nonzero(mask)
                background = n_counts/area
                val_info[i,2] = background
                prob_loc = poisson.pmf(K, np.pi * rho_max**2 * background * (duration/time_full)) 
                val_info[i,3] = prob_loc
                prob_glob = prob_loc * (area_of_sky / (np.pi * rho_max**2))
                val_info[i,4] = prob_glob
    return val_info



    









        
    
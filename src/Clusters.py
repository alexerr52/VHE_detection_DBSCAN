import numpy as np 
from sklearn.metrics.pairwise import haversine_distances
from sklearn.cluster import DBSCAN
from scipy.stats import poisson
from astropy.coordinates import SkyCoord, match_coordinates_sky
from astropy import units as u
from classes import Cluster

def Clustering(eps, min_samples, data): 
    coords = data[:, [1, 0]]  # [lat, lon] for haversine
    haversine_matrix = haversine_distances(coords)
    db = DBSCAN(eps=eps, min_samples=min_samples, metric='precomputed').fit(haversine_matrix) 
    cls_labels = db.labels_
    number_of_clusters = len(set(cls_labels)) - (1 if -1 in cls_labels else 0)
    print(f'Total number of clusters is {number_of_clusters}')
    clusters = [None] * number_of_clusters
    for i in range(number_of_clusters):
        cluster_data = data[cls_labels == i].copy()
        longitudes_deg = np.rad2deg(cluster_data[:, 0])
        if np.ptp(longitudes_deg) > 180: #checking for boundary cluster (near to l=180 deg)
            longitudes_deg = np.mod(longitudes_deg + 360, 360)
            cluster_data[:, 0] = np.deg2rad(longitudes_deg)
        clusters[i] = Cluster(cluster_data)
    data_noise = data[np.where(cls_labels == -1)]    
    return clusters, data_noise



def Validation(clusters, data_clear, area_of_sky, blim, llim, bcut): #array of objects of the Cluster class, background data points, boundaries of local region of estimating background
    val_info = np.zeros((len(clusters), 4)) #array with main information: K, background, p_loc, p_glob
    for i in range(len(clusters)):
        coords_cluster = clusters[i].get_coords()
        K = clusters[i].get_n_counts()
        val_info[i,0] = K
        center_of_cluster = np.array([clusters[i].get_center()]) #additional np.array([]) for using in haversine_distances
        #hav_matrix_of_cluster = np.rad2deg(haversine_distances(coords_cluster, center_of_cluster)) #this strange reshape give us result in [.., ...] format
        rho_max = clusters[i].get_rho_max()
        #rho_max = np.max(hav_matrix_of_cluster) # the most distant photon from center
        b_avg = np.rad2deg(clusters[i].get_center()[0])  # latitude of center
        l_avg = np.rad2deg(clusters[i].get_center()[1]) % 360 # longitude of center
        l_diff = np.abs(np.rad2deg(data_clear[:, 0]) - l_avg) # longitude difference 
        if np.abs(b_avg) > (blim + bcut): 
            b_diff = np.abs(np.rad2deg(data_clear[:, 1]) - b_avg) # latitude difference
            mask = (b_diff <= blim/2) & ((l_diff <= llim/2) | (l_diff >= 360 - llim/2)) 
            n_counts = np.count_nonzero(mask) # total number of photons in this 10x10 square
            area = np.deg2rad(llim) * (np.abs(np.sin(np.deg2rad(b_avg+blim/2)) - np.sin(np.deg2rad(b_avg-blim/2)))) * (180/np.pi)**2 #np.abs because in southern hemisphere (sin(b_avg+b_lim) - sin(b_avg-b_lim)) < 0
            background = n_counts / area
            val_info[i,1] = background
            prob_loc = poisson.pmf(K, np.pi * rho_max**2 * background) 
            val_info[i,2] = prob_loc
            prob_glob = prob_loc * (area_of_sky / (np.pi * rho_max**2)) # with bonferroni correction
            val_info[i,3] = prob_glob
            continue
        if np.abs(b_avg) < (blim + bcut):
            area = np.deg2rad(llim) * (np.sin(np.deg2rad((bcut+blim)))-np.sin(np.deg2rad(bcut))) * (180/np.pi)**2
            if b_avg > 0:
                mask = ((np.rad2deg((data_clear[:, 1])) > bcut) & (np.rad2deg((data_clear[:, 1])) < (bcut+blim))) & ((l_diff <= llim/2) | (l_diff >= 360 - llim/2))
                n_counts = np.count_nonzero(mask)
                background = n_counts/area
                val_info[i,1] = background
                prob_loc = poisson.pmf(K, np.pi * rho_max**2 * background)  
                val_info[i,2] = prob_loc
                prob_glob = prob_loc * (area_of_sky / (np.pi * rho_max**2))
                val_info[i,3] = prob_glob
            if b_avg < 0:
                mask = ((np.rad2deg((data_clear[:, 1])) < -bcut) & (np.rad2deg((data_clear[:, 1])) > -(bcut+blim))) & ((l_diff <= llim/2) | (l_diff >= 360 - llim/2))
                n_counts = np.count_nonzero(mask)
                background = n_counts/area
                val_info[i,1] = background
                prob_loc = poisson.pmf(K, np.pi * rho_max**2 * background) 
                val_info[i,2] = prob_loc
                prob_glob = prob_loc * (area_of_sky / (np.pi * rho_max**2))
                val_info[i,3] = prob_glob
    return val_info



    
    
    



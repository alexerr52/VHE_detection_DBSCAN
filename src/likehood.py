import numpy as np 
from sklearn.metrics.pairwise import haversine_distances 


def crab_likehood(Num_of_sim, K, distances_crab, center):
    idx_gen = np.arange(len(distances_crab))
    distances_crab0 = distances_crab[np.where(distances_crab[:, 1] == 0)]
    distances_crab1 = distances_crab[np.where(distances_crab[:, 1] == 1)]
    total_number_conv_0 = len(distances_crab0)
    total_number_conv_1 = len(distances_crab1)
    p_loc = np.zeros((Num_of_sim, K))
    np.random.seed(42)
    for i in range(Num_of_sim):
        ind = np.random.choice(idx_gen, size = K, replace = False)
        for j in range(K):
            if int(distances_crab[ind[j], 1]) == 0:
                idx0 = np.where(distances_crab0[:,0] == distances_crab[ind[j], 0])[0]
                p_loc[i, j] = np.sum(distances_crab0[:, 0] >= distances_crab0[idx0, 0]) / total_number_conv_0
            if int(distances_crab[ind[j], 1]) == 1:
                idx1 = np.where(distances_crab1[:,0] == distances_crab[ind[j], 0])[0]
                p_loc[i, j] = np.sum(distances_crab1[:, 0] >= distances_crab1[idx1, 0]) / total_number_conv_1
    crab_distr_likehood = -np.sum(np.log(p_loc), axis = 1)   
    return crab_distr_likehood


def calculating_arr_crab_likehood(clusters, Num_of_sim, distances_crab, center):
    num_of_cls = len(clusters)
    K_cls_all = np.zeros(num_of_cls)
    for i in range(num_of_cls):
        K_cls_all[i] = clusters[i].get_n_counts()
    K_cls_all = np.unique(K_cls_all).astype(int)
    arr_crab_distr_likehood = np.zeros((len(K_cls_all), Num_of_sim))
    for i, v in enumerate(K_cls_all):
        arr_crab_distr_likehood[i, :] = crab_likehood(Num_of_sim, v, distances_crab, center)
    return K_cls_all, arr_crab_distr_likehood    
        

def calculating_extended_likehood_all(arr_crab_distr_likehood, clusters, fit0, fit1, K_cls_all):
    Num_cls = len(clusters)
    P_ps = np.zeros(Num_cls)
    N_sim = arr_crab_distr_likehood.shape[1]
    for i in range(len(clusters)):
        K = int(clusters[i].get_n_counts())
        idx_ncount = np.where(K_cls_all == K)[0][0]
        arr_likehood_cls = np.zeros(K)
        data = clusters[i].get_data()
        idx0 = np.where(data[:,4] == 0)
        idx1 = np.where(data[:,4] == 1)
        coords = clusters[i].get_coords()
        center = clusters[i].get_center()
        distances_cls = clusters[i].get_distances()
        #distances_cls = np.rad2deg(haversine_distances(coords, center.reshape(1, -1)))
        arr_likehood_cls[idx0] = fit0.eval(x=distances_cls[idx0]).ravel()
        arr_likehood_cls[idx1] = fit1.eval(x=distances_cls[idx1]).ravel()
        likehood_cls = -np.sum(np.log(arr_likehood_cls)) 
        P_ps[i] = np.sum(arr_crab_distr_likehood[idx_ncount] > likehood_cls) / N_sim
    return P_ps   


def calculating_extended_likehood_custom_center(num_cls, arr_crab_distr_likehood, clusters, center, fit0, fit1, K_cls_all):
    Num_cls = len(clusters)
    N_sim = arr_crab_distr_likehood.shape[1]
    K = int(clusters[num_cls].get_n_counts())
    idx_ncount = np.where(K_cls_all == K)[0][0]
    arr_likehood_cls = np.zeros(K)
    data = clusters[num_cls].get_data()
    idx0 = np.where(data[:,4] == 0)
    idx1 = np.where(data[:,4] == 1)
    coords = clusters[num_cls].get_coords()
    #distances_cls = clusters[num_cls].get_distances()
    distances_cls = np.rad2deg(haversine_distances(coords, center.reshape(1, -1)))
    arr_likehood_cls[idx0] = fit0.eval(x=distances_cls[idx0]).ravel()
    arr_likehood_cls[idx1] = fit1.eval(x=distances_cls[idx1]).ravel()
    likehood_cls = -np.sum(np.log(arr_likehood_cls))  
    P_ps = np.sum(arr_crab_distr_likehood[idx_ncount] > likehood_cls) / N_sim
    return P_ps






    
    
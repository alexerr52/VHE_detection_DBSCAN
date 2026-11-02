import numpy as np 
from sklearn.metrics.pairwise import haversine_distances


class Cluster: #for more comfortable working with the resulting clusters
    def __init__(self, data):
        self.__data = data
        self.__coords = data[:, [1, 0]] #(b, l)
        self.__center = np.average(self.__coords, axis=0) #also b first!
        #self.__havmatrix!!
        self.__n_counts = len(data)
        self.__distances = np.rad2deg(haversine_distances(self.__coords, self.__center.reshape(1,-1))).reshape(1,-1)[0]
        self.__rho_max = np.max(self.__distances)
        '''
        X = np.rad2deg(np.hstack((np.vstack((self.__coords[:,0])), np.vstack((self.__coords[:,1])))))
        pca = PCA(n_components=2)  
        pca.fit(X)
        eigenvalues = pca.explained_variance_
        semi_axes = np.sqrt(eigenvalues)
        eigenvectors = pca.components_
        angle = np.degrees(np.arctan2(eigenvectors[0, 1], eigenvectors[0, 0]))
        self.__ellipse = np.hstack((semi_axes, angle))
        '''
    def get_data(self):
        return self.__data
    
    def get_coords(self):
        return self.__coords

    def get_center(self):
        return self.__center

    def get_n_counts(self):
        return self.__n_counts

    def get_distances(self):
        return self.__distances

    def get_rho_max(self):
        return self.__rho_max


class Transient(Cluster):
    def __init__(self, data):
        super().__init__(data)
        n_counts = self.get_n_counts()
        times = data[:, 3]
        self.__duration = (np.max(times) - np.min(times)) / 86400
    
    def get_duration(self):
        return self.__duration        
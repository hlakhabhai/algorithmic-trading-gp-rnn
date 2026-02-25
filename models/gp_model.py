from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C
import numpy as np

def train_gpr(X_train, y_train):
    '''
    kernel = RBF(length_scale=1.0) + WhiteKernel(noise_level=1.0)
    gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True)
    gp.fit(X_train, y_train)
    '''
    kernel = C(1.0,(1e-3,1e3))* RBF(length_scale=1.0, length_scale_bounds= (1e-2,1e2)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6,1))
    gpr =GaussianProcessRegressor(kernel=kernel,alpha=0.0, n_restarts_optimizer=3,  normalize_y=True)
    gpr.fit(X_train, y_train)
    return gpr

def generate_gp_signals(gpr, X, threshold=0.01):
    y_pred, y_std = gpr.predict(X, return_std=True)
    actions = np.where(y_std<threshold, np.sign(y_pred), 0)
    return actions, y_std

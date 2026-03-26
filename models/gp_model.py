from sklearn.gaussian_process import GaussianProcessRegressor, GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C, Matern
import numpy as np

def print_model_summary(gp_model):
    """
    Extract and display key kernel parameters for intepretation.
    """
    kernel = gp_model.kernel_
    while hasattr(kernel, 'k1'):
        kernel = kernel.k1
        

    current_l = np.exp(kernel.theta)
    bounds = np.exp(kernel.bounds)
    
    print(f"--- GP Price Model Summary---")
    print(f"Kernel:       {kernel}")
    print(f"Length Scale: {current_l[0]}") 
    print(f"Lower Bound:  {bounds[0][0]}")
    print(f"Upper Bound:  {bounds[0][1]}")
    print(f"Noise Level:  {gp_model.kernel_.get_params().get('k2__noise_level', 'N/A')}")
    print(f"------------------------------")



def train_gpr_rbf(X_train, y_train):
    """
    Train Gaussian Process Regressor with RBF Kernel.

    RBF assumes smooth underlying function and serves as standard baseline
    WhiteKernel models observation noise.
    ConstantKernel scales the overall signal.
    
    Multiple restarts helps avoid poor local optimal during kernel hyperparameter optimisation
    by restarting optimiser from random initial values multiple times,
    to increase chance of finding global optima.
    """
    kernel = C(1.0,(1e-3,1e3))* RBF(length_scale=1.0, length_scale_bounds= (1e-2,1e2)) + WhiteKernel(noise_level=1e-3, noise_level_bounds=(1e-6,1))
    gpr =GaussianProcessRegressor(kernel=kernel,alpha=0.0, n_restarts_optimizer=3,  normalize_y=True)
    gpr.fit(X_train, y_train)
    print_model_summary(gpr)
    return gpr

def train_gpr_matern(X_train,y_train):
    """
    Train Gaussian Process Regressor with Matern Kernel.

    Matern Kernel with nu=2.5(v)/smoothness allows for less smooth functions,
    making it potentially more flexible for financial time series data.
    """
    kernel = C(1.0,(1e-3,1e3)) * Matern(length_scale=1.0,length_scale_bounds=(1e-2,1e2),nu=2.5) + WhiteKernel(noise_level=1e-3,noise_level_bounds=(1e-6,1))
    gpr=GaussianProcessRegressor(kernel=kernel, alpha=0.0,n_restarts_optimizer=3 , normalize_y=True)
    gpr.fit(X_train,y_train)
    print_model_summary(gpr)
    return gpr

def train_gpc_rbf(X_train,y_train):
    """
    Train Gaussian Process Classifier with RBF kernel for directional prediction.
    """
    kernel = C(1.0,(1e-3,1e3)) *RBF(length_scale=1.0, length_scale_bounds=(1e-1,1e2))
    gpc = GaussianProcessClassifier(kernel=kernel,n_restarts_optimizer=3,max_iter_predict=100)
    gpc.fit(X_train,y_train)
    print_model_summary(gpc)
    return gpc

def train_gpc_matern(X_train,y_train):
    """
    Train Gaussian Process Classifier with Matern kernel for directional prediction
    """
    kernel = C(1.0,(1e-3,1e3)) * Matern(length_scale=1.0, length_scale_bounds=(1e-1,1e2),nu=2.5)
    gpc = GaussianProcessClassifier(kernel=kernel,n_restarts_optimizer=3,max_iter_predict=100)
    gpc.fit(X_train,y_train)
    print_model_summary(gpc)
    return gpc
    


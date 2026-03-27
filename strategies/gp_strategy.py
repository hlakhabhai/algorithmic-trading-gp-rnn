import numpy as np
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score
from evaluation.analysis import compare_to_benchmark
from features.gp_features import prepare_features, scale_features, train_test_split
from models.gp_model import train_gpr_rbf, train_gpr_matern, train_gpc_rbf, train_gpc_matern
from backtesting.engine import backtest
from visualisation.plots import plot_gp_strategy, plot_strategy_returns

def run_regression(label, train_function, X_train_scaled,X_test_scaled, y_train, y_test):
    """
    Train Gaussian process regression model and evaluate it's performancee.

    Also generates trading signals based on prediction confidence/uncertainty (y_std).
    """

    print(f"\n{'='*30}")
    print(f"GP Regression ({label})")
    print(f"{'='*30}")

    gpr = train_function(X_train_scaled,y_train)
    print(f"Optimised kernel: {gpr.kernel_}")

    y_pred,y_std = gpr.predict(X_test_scaled,return_std=True)

    # Average square difference between actual & predicted values, lower is better
    # Calclation: mean((y_test - y_pred)^2)
    mse = mean_squared_error(y_test, y_pred)

    # A measure of how much better the model is than just guessing the average.
    # Compares model's errors (RSS) to total variation in data (TSS).
    # Calculation: 1-(RSS/TSS) or 1-(Unexplained Error/Total Variation)
    r2 = r2_score(y_test, y_pred)

    # Strength of linear relationship between actual and predicted values, range from -1 to 1.
    # Calculation: Covariance(y_test,y_pred) / (std(y_test)*std(y_pred))
    correlation = np.corrcoef(y_test, y_pred)[0,1]

    print(f"MSE:              {mse}")
    print(f"R2:               {r2}")
    print(f"Correlation:      {correlation}")

    #Average std of GP predictions, reflects model's "confidence"
    print(f"Mean uncertainty: {np.mean(y_std)}")

    #Use predictive uncertainty to filter trades:
    #Only acts when model confidence (low y_std) is sufficiently high,
    #this filters out low-confidence predictions, improving robustness.
    threshold = np.percentile(y_std,30)
    signals= np.where((y_std < threshold),np.sign(y_pred),0)

    print(f"Number of trades: {np.sum(signals!=0)}")

    return gpr,y_pred, y_std, signals

def run_classification(label,train_function, X_train_scaled, X_test_scaled, y_class_train,y_class_test):
    """
    Train Gaussian Process Classifier and evaluate directional accuracy
    """
    
    print(f"\n{'='*30}")
    print(f"GP Classification ({label})")
    print(f"\n{'='*30}")
    
    gpc = train_function(X_train_scaled,y_class_train)
    print(f"Optimised Kernel: {gpc.kernel_}")
    y_pred_class = gpc.predict(X_test_scaled)

    accuracy = accuracy_score(y_class_test,y_pred_class)
    print(f"Directional Accuracy: {accuracy} (random chance = 0.5)")
    print(f"Number of trades: {np.sum(y_pred_class!= 0)}")

    return gpc,y_pred_class



def run_gp_strategy(data):
    """
    Runs all four GP strategy variants, RBF & Matern, Regression & Classification
    Returns the backtested portfolio values and trained models of each variant.
    """
    data = data.copy()
    X, y, y_class, indices = prepare_features(data)
    print("Feature matrix shape:", X.shape)
    print("Target shape:", y.shape)
    print("NaNs in X:", np.isnan(X).sum())
    print("NaNs in y:", np.isnan(y).sum())


    X_train, X_test, y_train, y_test,y_class_train, y_class_test, indices_train, indices_test = train_test_split(X, y,y_class, indices)
    print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]} ")
    
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    # Limited training set size due to GP computation complexity of (O(n^3))
    # Training with full data set is expensive computationally.
    X_train_scaled = X_train_scaled[-2000:]
    y_train = y_train[-2000:]
    y_class_train = y_class_train[-2000:]


    gpr_rbf,y_pred_rbf,y_std_rbf,signals_rbf, = run_regression("RBF",train_gpr_rbf,X_train_scaled,X_test_scaled,y_train,y_test)
    gpr_matern,y_pred_matern, y_std_matern, signals_matern = run_regression("Matern",train_gpr_matern,X_train_scaled, X_test_scaled, y_train,y_test)

    gpc_rbf,signals_class_rbf = run_classification("RBF", train_gpc_rbf,X_train_scaled, X_test_scaled, y_class_train, y_class_test)
    gpc_matern, signals_class_matern = run_classification("Matern", train_gpc_matern,X_train_scaled,X_test_scaled,y_class_train, y_class_test)

    print(f"\n{'='*30}")
    print("Backtest Comparison")
    print(f"{'='*30}")

    results = {}
    for label,signals in [
        ("RBF Regression", signals_rbf),
        ("Matern Regression", signals_matern),
        ("RBF Classification", signals_class_rbf),
        ("Matern Classification", signals_class_matern)]:
        df_test = data.loc[indices_test].copy()
        df_test['signal'] = signals
        portfolio_values = backtest(df_test)
        print(f"\n+++ {label} +++")
        compare_to_benchmark(portfolio_values,data.loc[indices_test])
        plot_strategy_returns(portfolio_values,title=f"GP {label} Strategy Returns")
        results[label] = portfolio_values

    market_returns = np.exp(y_test) - 1
    
    cumulative_market = (1 + market_returns).cumprod()
    for label,y_pred,y_std,signals in [
        ("RBF",y_pred_rbf, y_std_rbf, signals_rbf),
        ("Matern ",y_pred_matern, y_std_matern,signals_matern)]:
        strategy_returns = signals * market_returns
        cumulative_strategy = (1 + strategy_returns).cumprod()
        plot_gp_strategy(indices_test,y_test,y_pred, y_std,cumulative_market,cumulative_strategy,label=label)
    return results, gpr_rbf, gpr_matern, gpc_rbf, gpc_matern

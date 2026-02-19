import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.api as sm
from scipy import stats
from sklearn.linear_model import LinearRegression

class ForecastingMethods:
    """
    A collection of nonparametric and parametric forecasting methods and evaluation tools
    based on the Business Data Science Course 'Forecasting Methods' (2026).
    
    Includes:
    - Simple Methods (Running Avg, RW, Trend)
    - Exponential Smoothing (Simple, Holt-Winters)
    - Box-Jenkins (AR, MA, ARMA)
    - Evaluation metrics and reports
    
    Notation:
    - Y_t: Observed value at time t
    - Y_hat_t: Forecast for time t
    - U_t: Forecast error (Y_t - Y_hat_t)
    """

    # ==========================================
    # Evaluation Functions 
    # ==========================================

    @staticmethod
    def calculate_metrics(y_true, y_pred, start_index=None, method_name="Method"):
        """
        Calculates forecast precision measures.
        Allows specifying a start_index (tau) to skip initial observations
        or to evaluate on a specific test set.
        """
        y_t = np.array(y_true)
        y_hat = np.array(y_pred)
        
        if start_index is None:
            # Default: Skip indices where forecast is NaN
            mask = ~np.isnan(y_t) & ~np.isnan(y_hat)
        else:
            # Create a mask starting from start_index
            mask = np.zeros(len(y_t), dtype=bool)
            if start_index < len(y_t):
                mask[start_index:] = True
            # Also ensure we don't calculate on NaNs within the range
            mask = mask & ~np.isnan(y_t) & ~np.isnan(y_hat)

        # Apply mask
        eval_y = y_t[mask]
        eval_hat = y_hat[mask]
        
        if len(eval_y) == 0:
            return {
                "Method": method_name,
                "ME": np.nan, "MAE": np.nan, "MAPE": np.nan, "MSE": np.nan
            }

        # Forecast Errors: U_t = Y_t - Y_hat_t
        u_t = eval_y - eval_hat
        
        # Formulas for metrics
        me = np.mean(u_t)
        mae = np.mean(np.abs(u_t))
        
        # MAPE uses |Y_t| in denominator
        with np.errstate(divide='ignore', invalid='ignore'):
            pe = np.abs(u_t / eval_y)
            pe = pe[~np.isinf(pe)] # Remove infinity if Y_t was 0
            mape = np.mean(pe) * 100
        
        mse = np.mean(u_t**2)
        
        return {
            "Method": method_name,
            "ME": me,
            "MAE": mae,
            "MAPE": mape,
            "MSE": mse
        }

    @staticmethod
    def generate_detailed_report(y_true, y_pred, start_index=0):
        """
        Generates a detailed forecasting report table
        """
        T = len(y_true)
        data = []
        
        for t in range(start_index, T):
            Y = y_true[t]
            F = y_pred[t]
            
            if np.isnan(F) or np.isnan(Y):
                continue
                
            U = Y - F
            abs_U = abs(U)
            pct_U = (abs_U / abs(Y)) * 100 if Y != 0 else np.nan
            U_sq = U**2
            
            data.append({
                "Time": t + 1,
                "Y_t": Y,
                "Y_hat": F,
                "U_t": U,
                "|U_t|": abs_U,
                "% |U_t|": pct_U,
                "U_t^2": U_sq
            })
            
        df = pd.DataFrame(data)
        return df

    @staticmethod
    def compare_forecasts(y_true, forecasts_dict, start_index=None):
        """
        Generates a comparison table for multiple methods.
        """
        results = []
        for name, preds in forecasts_dict.items():
            metrics = ForecastingMethods.calculate_metrics(y_true, preds, start_index, name)
            results.append(metrics)
            
        df = pd.DataFrame(results)
        cols = ["Method", "ME", "MAE", "MAPE", "MSE"]
        return df[cols].set_index("Method")

    # ==========================================
    # 1. Simple Methods 
    # ==========================================

    @staticmethod
    def running_average(y):
        """
        Running Average Forecast.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        for t in range(1, T):
            forecasts[t] = np.mean(y[:t])
        return forecasts

    @staticmethod
    def random_walk(y):
        """
        Random Walk Forecast.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        forecasts[1:] = y[:-1]
        return forecasts

    @staticmethod
    def expert_forecast(y, E):
        """
        Expert Forecast.
        """
        T = len(y)
        forecasts = np.full(T, float(E))
        return forecasts

    # ==========================================
    # 2. Exponential Smoothing
    # ==========================================

    @staticmethod
    def simple_exponential_smoothing(y, alpha):
        """
        Simple Exponential Smoothing (ES) .
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        # Initialization: Y_hat_1 = Y_1 (not a real forecast)
        current_forecast = y[0] 
        
        for t in range(0, T-1):
            next_pred = alpha * y[t] + (1 - alpha) * current_forecast
            forecasts[t+1] = next_pred
            current_forecast = next_pred
            
        return forecasts

    # ==========================================
    # 3. Trend Methods
    # ==========================================

    @staticmethod
    def running_trend(y):
        """
        Running Trend Forecast.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        for t in range(2, T):
            y_past = y[:t]
            time_idxs = np.arange(1, t + 1)
            
            t_bar = np.mean(time_idxs)
            y_bar = np.mean(y_past)
            
            num = np.sum((time_idxs - t_bar) * y_past)
            den = np.sum((time_idxs - t_bar)**2)
            
            b_slope = num / den if den != 0 else 0
            a_intercept = y_bar - b_slope * t_bar
            
            forecast_time = t + 1
            forecasts[t] = a_intercept + b_slope * forecast_time
            
        return forecasts

    @staticmethod
    def random_walk_plus_drift(y):
        """
        Random Walk Plus Drift.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        for t in range(2, T):
            past_data = y[:t]
            diffs = np.diff(past_data)
            drift = np.mean(diffs)
            forecasts[t] = y[t-1] + drift
            
        return forecasts

    # ==========================================
    # 4. Holt-Winters (Trend)
    # ==========================================

    @staticmethod
    def double_exponential_smoothing(Y_data, alpha, beta):
        T = len(Y_data)
        L = np.zeros(T)
        G = np.zeros(T)
        F = np.full(T, np.nan)
        
        L[0] = Y_data[0] 
        G[0] = Y_data[1] - Y_data[0]
        
        for t in range(1, T):
            F[t] = L[t-1] + G[t-1]
            
            L[t] = alpha * Y_data[t] + (1 - alpha) * (L[t-1] + G[t-1])
            G[t] = beta * (L[t] - L[t-1]) + (1 - beta) * G[t-1] 
            
        return F

    @staticmethod
    def estimate_double_exponential_smoothing(y_subset):
        """
        Find the alpha and beta that best fit the provided y_subset.
        """
        best_sse = np.inf
        best_params = (0.01, 0.01)
        
        # Use grid search. Note: optimal values often occur at the boundary (1.0).
        # It's recommended to search from 1.0 down to 0, or ensure 1.0 is included.
        for a in np.linspace(1.0, 0.01, 100): 
            for b in np.linspace(1.0, 0.01, 100):
                preds = ForecastingMethods.double_exponential_smoothing(y_subset, a, b)
                
                # Compute SSE only over indices with forecasts (start at index 2)
                # because initial levels are used for initialization and early forecasts
                # may be exact by construction.
                error = y_subset[2:] - preds[2:] 
                sse = np.sum(error**2)
                
                if sse < best_sse:
                    best_sse = sse
                    best_params = (a, b)
                    
        return best_params
    
    # ==========================================
    # 5. Seasonal Methods
    # ==========================================

    @staticmethod
    def seasonal_random_walk(y, S):
        """
        Seasonal Random Walk.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        if T > S:
            forecasts[S:] = y[:-S]
        return forecasts

    @staticmethod
    def seasonal_random_walk_plus_drift(y, S):
        """
        Seasonal Random Walk Plus Drift.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        for t in range(S + 1, T):
            base_val = y[t-S]
            indices = np.arange(S, t)
            seasonal_diffs = y[indices] - y[indices - S]
            drift = np.mean(seasonal_diffs)
            forecasts[t] = base_val + drift
            
        return forecasts

    @staticmethod
    def seasonal_holt_winters_multiplicative(y, S, alpha, beta, gamma):
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        L = np.full(T, np.nan) 
        G = np.zeros(T)
        H = np.zeros(T)
        
        if T < 2 * S: return forecasts, L
            
        # Initialization [cite: 1321, 1322]
        L_S = np.mean(y[:S])
        L[S-1] = L_S
        
        mean_next_S = np.mean(y[S:2*S])
        G_S = (mean_next_S - L_S) / S
        G[S-1] = G_S
        
        for j in range(S):
            H[j] = y[j] / L_S
            
        
        for t in range(S, T):
            forecasts[t] = H[t-S] * (L[t-1] + G[t-1])

            prev_H = H[t-S]
            # Update current level L[t]
            L[t] = alpha * (y[t] / prev_H) + (1 - alpha) * (L[t-1] + G[t-1])
            G[t] = beta * (L[t] - L[t-1]) + (1 - beta) * G[t-1]
            H[t] = gamma * (y[t] / L[t]) + (1 - gamma) * prev_H
            
        return forecasts


    @staticmethod
    def seasonal_holt_winters_additive(y, S, alpha, beta, gamma):

        """
        Holt-Winters Additive Seasonal Model, returns forecasts and internal states
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        
        L = np.zeros(T)
        G = np.zeros(T)
        H = np.zeros(T)
        
        # Initialization using first S observations
        L_init = np.mean(y[:S])
        L[S-1] = L_init
        
        # Initial growth
        if len(y) >= 2*S:
            mean_next_S = np.mean(y[S:2*S])
            G_init = (mean_next_S - L_init) / S
        else:
            G_init = 0
        G[S-1] = G_init
        
        # Initial seasonal factors
        for j in range(S):
            H[j] = y[j] - L_init
        
        
        for t in range(S, T):
            if t < T:
                forecasts[t] = L[t-1] + G[t-1] + H[t-S]

            prev_H = H[t - S]
            L[t] = alpha * (y[t] - prev_H) + (1 - alpha) * (L[t-1] + G[t-1])
            G[t] = beta * (L[t] - L[t-1]) + (1 - beta) * G[t-1]
            H[t] = gamma * (y[t] - L[t]) + (1 - gamma) * prev_H
        
        return forecasts, L, G, H
    
    # ==========================================
    # 6. Box-Jenkins Methods (AR, MA, ARMA)
    # ==========================================

    @staticmethod
    def estimate_ar1(y):
        """
        Estimates AR(1) parameters using OLS.
        Model: Y_t = mu + phi * Y_{t-1} + epsilon_t
        Returns: (mu, phi, sigma)
        """
        y = np.asarray(y)
        if len(y) < 2:
            return 0.0, 0.0, 0.0
        
        y_dep = y[1:]
        y_lag = y[:-1].reshape(-1, 1)
        
        model = LinearRegression().fit(y_lag, y_dep)
        
        mu = model.intercept_
        phi = model.coef_[0]
        residuals = y_dep - model.predict(y_lag)
        
        # FIX: Calculate unbiased variance (N-2) and take the square root to get sigma
        n_pairs = len(residuals)
        if n_pairs > 2:
            sigma2 = np.sum(residuals**2) / (n_pairs - 2) 
            sigma = np.sqrt(sigma2)
        else:
            sigma = 0.0
            
        return mu, phi, sigma
    

    @staticmethod
    def estimate_ar_p(y, p):
        """
        Estimates AR(p) parameters using OLS.
        Model: Y_t = mu + phi_1*Y_{t-1} + ... + phi_p*Y_{t-p}
        Returns: (mu, [phi_1, ..., phi_p])
        """
        T = len(y)
        if T <= p:
            return 0.0, np.zeros(p)
            
        Y_target = y[p:]
        X_matrix = np.ones((len(Y_target), p + 1)) 
        
        for i in range(len(Y_target)):
            current_idx = p + i
            lags = y[current_idx-p : current_idx][::-1] 
            X_matrix[i, 1:] = lags
            
        beta, _, _, _ = np.linalg.lstsq(X_matrix, Y_target, rcond=None)
        
        mu_hat = beta[0]
        phis = beta[1:]
        return mu_hat, phis

    @staticmethod
    def estimate_ma1(y):
        """
        Estimates MA(1) parameters by minimizing Sum of Squared Errors (Conditional MLE).
        Model: Y_t = mu + epsilon_t + theta * epsilon_{t-1}
        Assumes e_0 = 0.
        """
        def ma1_sse(params, y_data):
            mu, theta = params
            if abs(theta) >= 1: return 1e10 # Invertibility
            
            T = len(y_data)
            e = 0 
            sse = 0
            for t in range(T):
                e_current = y_data[t] - mu - theta * e
                sse += e_current**2
                e = e_current
            return sse

        initial_guess = [np.mean(y), 0.0]
        result = minimize(ma1_sse, initial_guess, args=(y,), method='L-BFGS-B', 
                          bounds=[(None, None), (-0.99, 0.99)])
        return result.x[0], result.x[1]

    @staticmethod
    def estimate_arma11(y):
        """
        Estimates ARMA(1,1) parameters minimizing MSE.
        Model: Y_t = mu + phi*Y_{t-1} + epsilon_t + theta*epsilon_{t-1}
        Assumes e_0 = 0.
        """
        def arma11_sse(params, y_data):
            mu, phi, theta = params
            if abs(phi) >= 1 or abs(theta) >= 1: return 1e10
            
            T = len(y_data)
            e = 0 
            sse = 0
            
            # Start from t=1 to allow Y_{t-1}
            for t in range(1, T):
                y_prev = y_data[t-1]
                pred = mu + phi * y_prev + theta * e
                e_current = y_data[t] - pred
                sse += e_current**2
                e = e_current
            return sse

        initial_guess = [np.mean(y), 0.0, 0.0]
        result = minimize(arma11_sse, initial_guess, args=(y,), method='L-BFGS-B',
                          bounds=[(None, None), (-0.99, 0.99), (-0.99, 0.99)])
        return result.x[0], result.x[1], result.x[2]

    # ==========================================
    # 7. Rolling / Multi-step Forecasting Logic 
    # ==========================================

    @staticmethod
    def forecast_ar1_series(y, start_index, h=1, re_estimate=False):
        """
        Generates h-step ahead forecasts for AR(1) starting from start_index.
        Optionally re-estimates parameters at each step.
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        # Initial estimate on history
        if not re_estimate:
            train = y[:start_index]
            mu, phi, _ = ForecastingMethods.estimate_ar1(train)
        
        for t in range(start_index, T - h + 1):
            history = y[:t] 
            
            if re_estimate:
                mu, phi, _ = ForecastingMethods.estimate_ar1(history)
            
            # Forecast h-steps ahead
            y_T = history[-1]
            
            # Formula: mu * sum(phi^j) + phi^h * Y_T
            term1 = mu * np.sum([phi**j for j in range(h)])
            term2 = (phi**h) * y_T
            pred = term1 + term2
            
            target_idx = t + h - 1
            if target_idx < T:
                forecasts[target_idx] = pred
                
        return forecasts

    @staticmethod
    def forecast_ma1_series(y, start_index, h=1, re_estimate=False):
        """
        Generates h-step ahead forecasts for MA(1).
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        if not re_estimate:
            train = y[:start_index]
            mu, theta = ForecastingMethods.estimate_ma1(train)
            
        for t in range(start_index, T - h + 1):
            history = y[:t]
            
            if re_estimate:
                mu, theta = ForecastingMethods.estimate_ma1(history)
            
            # Recover epsilon_T (last residual) by running recursion
            e = 0
            for val in history:
                e = val - mu - theta * e
            
            # Forecast
            if h == 1:
                pred = mu + theta * e
            else:
                pred = mu
            
            target_idx = t + h - 1
            if target_idx < T:
                forecasts[target_idx] = pred
                
        return forecasts

    @staticmethod
    def forecast_arma11_series(y, start_index, h=1, re_estimate=False):
        """
        Generates h-step ahead forecasts for ARMA(1,1).
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        if not re_estimate:
            train = y[:start_index]
            mu, phi, theta = ForecastingMethods.estimate_arma11(train)
            
        for t in range(start_index, T - h + 1):
            history = y[:t]
            if len(history) < 2: continue
            
            if re_estimate:
                mu, phi, theta = ForecastingMethods.estimate_arma11(history)
            
            # Recover state (e_T)
            e = 0
            for i in range(1, len(history)):
                y_curr = history[i]
                y_prev = history[i-1]
                pred_in_sample = mu + phi * y_prev + theta * e
                e = y_curr - pred_in_sample
            
            # Recursive forecast
            last_y = history[-1]
            last_e = e
            
            current_pred = 0
            
            for step in range(1, h + 1):
                # E[epsilon_{T+k}] = 0 for k > 0
                term_ma = theta * last_e if step == 1 else 0
                term_ar = phi * last_y
                
                step_pred = mu + term_ar + term_ma
                
                # Update for next step
                last_y = step_pred
                # last_e is effectively 0 for subsequent steps
            
            target_idx = t + h - 1
            if target_idx < T:
                forecasts[target_idx] = last_y
                
        return forecasts

    @staticmethod
    def forecast_ar_p_series(y, p, start_index, h=1, re_estimate=False):
        """
        Generates h-step ahead forecasts for AR(p).
        """
        T = len(y)
        forecasts = np.full(T, np.nan)
        
        if not re_estimate:
            train = y[:start_index]
            mu, phis = ForecastingMethods.estimate_ar_p(train, p)
            
        for t in range(start_index, T - h + 1):
            history = y[:t]
            if len(history) < p: continue
            
            if re_estimate:
                mu, phis = ForecastingMethods.estimate_ar_p(history, p)
            
            # Recursive forecast
            past_values = list(history[-p:][::-1]) # [Y_T, Y_{T-1}, ...]
            
            current_pred = 0
            for step in range(1, h + 1):
                val = mu
                for k in range(p):
                    val += phis[k] * past_values[k]
                
                current_pred = val
                
                past_values.insert(0, current_pred)
                past_values.pop()
                
            target_idx = t + h - 1
            if target_idx < T:
                forecasts[target_idx] = current_pred
                
        return forecasts

# ==========================================
    # 5. State Space Methods (Kalman Filter)
    # ==========================================

    @staticmethod
    def run_kalman_filter(y, T_mat, Z_mat, H_val, Q_mat, R_mat, a1, P1):
        """
        Runs the Kalman Filter.
        Returns filtered states (a_t|t), predicted states (a_t+1), and forecasts (y_hat).
        """
        N = len(y)
        m = len(a1)
        K_history = []

        
        a_pred = np.zeros((N + 1, m)) # a_t (predicted state given t-1)
        P_pred = np.zeros((N + 1, m, m)) # P_t
        a_filt = np.zeros((N, m)) # a_t|t (filtered state given t)
        y_hat = np.full(N, np.nan) # One-step ahead forecast
        
        # Initialization
        a_pred[0] = a1
        P_pred[0] = P1
        
        
        for t in range(N):
            # 1. Forecast Observation
            # y_hat_t = Z * a_t
            pred = np.dot(Z_mat, a_pred[t])
            y_hat[t] = pred
            
            # Check for missing/future
            obs = y[t]
            is_missing = np.isnan(obs)
            
            if is_missing:
                # When observation is missing: K -> 0
                # Filtered state = Predicted state (no new info)
                a_filt[t] = a_pred[t]
                # Store zero gain (matching state dimension)
                K_history.append(np.zeros(m) if m > 1 else 0.0)
                
                # Prediction for next step (pure extrapolation)
                a_next = np.dot(T_mat, a_pred[t])
                P_next = np.dot(np.dot(T_mat, P_pred[t]), T_mat.T) + np.dot(np.dot(R_mat, Q_mat), R_mat.T)
                
            else:
                # 2. Update (Filtering)
                v = obs - pred # Innovation
                F = np.dot(np.dot(Z_mat, P_pred[t]), Z_mat.T) + H_val # Innovation variance
                F_inv = 1.0 / F 
                
                # Kalman Gain for Filtering: K_filt = P Z' F^-1
                # Note: This is NOT the K_t in that reference (which is T*K_filt).
                # We calculate filtered state first.
                K_filt = np.dot(P_pred[t], Z_mat.T) * F_inv
                # Store gain (scalar or vector)
                K_history.append(float(K_filt) if m == 1 else K_filt.copy())
                
                # Filtered State: a_t|t = a_t + K_filt * v
                a_filt[t] = a_pred[t] + K_filt * v
                
                # Filtered Variance: P_t|t = P_t - K_filt * F * K_filt'
                # (Standard Joseph form or simple form)
                P_filt = P_pred[t] - np.outer(K_filt, K_filt) * F
                
                # 3. Prediction for next step
                # a_t+1 = T * a_t|t
                a_next = np.dot(T_mat, a_filt[t])
                P_next = np.dot(np.dot(T_mat, P_filt), T_mat.T) + np.dot(np.dot(R_mat, Q_mat), R_mat.T)
            
            a_pred[t+1] = a_next
            P_pred[t+1] = P_next
            
        return {
            "y_pred": y_hat,       # y_hat_t (Forecast for t given t-1)
            "filtered_states": a_filt, # a_t|t (Signal extraction)
            "predicted_states": a_pred, # a_t (State prediction)
            "state_vars": P_pred,
            "kalman_gains": np.array(K_history)
        }

    @staticmethod
    def forecast_local_level(y, sigma_eps, sigma_eta):
        """
        Local Level (LL) Model using Kalman Filter.
        """
        T_mat = np.array([[1.0]])
        Z_mat = np.array([1.0])
        R_mat = np.array([[1.0]])
        Q_mat = np.array([[sigma_eta**2]])
        H_val = sigma_eps**2
        
        # Diffuse Initialization
        a1 = np.array([0.0])
        P1 = np.array([[H_val * 1e7]])
        
        return ForecastingMethods.run_kalman_filter(y, T_mat, Z_mat, H_val, Q_mat, R_mat, a1, P1)

    @staticmethod
    def forecast_local_linear_trend(y, sigma_eps, sigma_eta, sigma_xi):
        """
        Local Linear Trend (LLT) Model.
        alpha = [mu, beta]'
        """
        T_mat = np.array([[1.0, 1.0], [0.0, 1.0]])
        Z_mat = np.array([1.0, 0.0])
        R_mat = np.eye(2)
        Q_mat = np.array([[sigma_eta**2, 0.0], [0.0, sigma_xi**2]])
        H_val = sigma_eps**2
        
        a1 = np.array([0.0, 0.0])
        P1 = np.eye(2) * (H_val * 1e7)
        
        return ForecastingMethods.run_kalman_filter(y, T_mat, Z_mat, H_val, Q_mat, R_mat, a1, P1)

    @staticmethod
    def forecast_local_level_seasonal(y, S, sigma_eps, sigma_eta, sigma_omega):
        """
        Local Level + Dummy Seasonal Model.
        y_t = mu_t + gamma_t + eps_t
        mu_{t+1} = mu_t + eta_t
        gamma_{t+1} = -sum(gamma_{t...}) + omega_t
        
        State vector alpha = [mu, gamma_1, ..., gamma_{S-1}]' (Size S)
        """
        m = S # 1 for mu + S-1 for seasonal
        
        # Transition Matrix T
        # mu_t+1 = mu_t
        # gamma_{1, t+1} = -gamma_{1,t} - ... - gamma_{S-1,t} (Sum constraint)
        # gamma_{j, t+1} = gamma_{j-1, t} (Shift)
        
        T_mat = np.zeros((m, m))
        T_mat[0, 0] = 1.0 # mu equation
        
        # Seasonal part
        # Row 1 (gamma_1 next): -1 for all current gammas
        T_mat[1, 1:] = -1.0
        # Shift rows: gamma_2 = gamma_1, etc.
        for i in range(2, m):
            T_mat[i, i-1] = 1.0
            
        # Observation Matrix Z: y = mu + gamma_1
        Z_mat = np.zeros(m)
        Z_mat[0] = 1.0
        Z_mat[1] = 1.0 # First seasonal component
        
        # Noise Matrix R & Q
        # eta affects mu, omega affects gamma_1
        R_mat = np.zeros((m, 2))
        R_mat[0, 0] = 1.0 # eta
        R_mat[1, 1] = 1.0 # omega
        
        Q_mat = np.diag([sigma_eta**2, sigma_omega**2])
        H_val = sigma_eps**2
        
        a1 = np.zeros(m)
        P1 = np.eye(m) * (H_val * 1e7)
        
        return ForecastingMethods.run_kalman_filter(y, T_mat, Z_mat, H_val, Q_mat, R_mat, a1, P1)

    @staticmethod
    def impute_missing_values(y, model_func, **params):
        """
        Wrapper to perform missing value imputation using a state space model.
        Simply passes the data (with NaNs) to the filter and returns the smoothed curve.
        """
        kf_result = model_func(y, **params)
        # For imputation, we usually prefer the 'predicted' y_hat or 'smoothed' (future).
        # The filter returns y_hat_t = Z * a_t. 
        # In missing regions, this is the extrapolation.
        return kf_result["y_pred"]

    @staticmethod
    def forecast_kalman_multi_step(y, model_type, params, h=2, start_index=30):
        """
        Generates h-step ahead forecasts using State Space models.
        """
        T_total = len(y)
        forecasts = np.full(T_total, np.nan)
        
        # Define matrices based on model type
        if model_type == 'LL':
            T_mat = np.array([[1.0]])
            Z_mat = np.array([1.0])
            R_mat = np.array([[1.0]])
            Q_mat = np.array([[params['sigma_eta']**2]])
            H_val = params['sigma_eps']**2
            m = 1
        elif model_type == 'LLT':
            T_mat = np.array([[1.0, 1.0], [0.0, 1.0]])
            Z_mat = np.array([1.0, 0.0])
            R_mat = np.eye(2)
            Q_mat = np.array([[params['sigma_eta']**2, 0.0], [0.0, params.get('sigma_xi', 0)**2]])
            H_val = params['sigma_eps']**2
            m = 2
            
        a1 = np.zeros(m)
        P1 = np.eye(m) * (H_val * 1e7)
        
        # Run filter once to get all a_t (predicted states)
        kf_result = ForecastingMethods.run_kalman_filter(y, T_mat, Z_mat, H_val, Q_mat, R_mat, a1, P1)
        # predicted_states[t] is a_t (estimate given y_0...y_{t-1})
        # After processing y_t, we have a_{t+1} (predicted_states[t+1])
        predicted_states = kf_result["predicted_states"]
        
        for t in range(start_index, T_total - h + 1):
            # We stand at time t (observation y_t available).
            # We want forecast for y_{t+h}.
            # The filter has already computed a_{t+1} (based on 1..t).
            a_next = predicted_states[t+1]
            
            # Project forward h-1 more steps
            curr_state = a_next
            for _ in range(h - 1):
                curr_state = np.dot(T_mat, curr_state)
            
            pred = np.dot(Z_mat, curr_state)
            
            if t + h < T_total:
                forecasts[t + h] = pred
                
        return forecasts


# ==========================================
    # Statistical Tests (MZ & DM) - NEW
    # ==========================================


    @staticmethod
    def perform_mz_test(y_true, y_pred, alpha=0.05):
        """
        Mincer-Zarnowitz Test.
        Regression: Y_t = mu + beta * Y_hat_t + error
        H0: mu = 0 and beta = 1 (Unbiased and Efficient)
        """
        # Align data (remove NaNs)
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred)
        y = y_true[mask]
        x = y_pred[mask]
        
        if len(y) < 3:
            return {"MZ_p_value": np.nan, "Conclusion": "Insufficient Data"}

        # Add constant for intercept (mu)
        X = sm.add_constant(x)
        
        try:
            model = sm.OLS(y, X).fit()
            # Joint hypothesis test: const=0, x1=1
            hypotheses = '(const = 0), (x1 = 1)'
            f_test = model.f_test(hypotheses)
            p_value = f_test.pvalue
            
            return {
                "MZ_p_value": p_value,
                "Intercept": model.params[0],
                "Slope": model.params[1],
                "Conclusion": "Reject H0 (Biased)" if p_value < alpha else "Fail to Reject H0 (Unbiased)"
            }
        except:
            return {"MZ_p_value": np.nan, "Conclusion": "Error"}


    @staticmethod
    def perform_dm_test(y_true, y_pred_1, y_pred_2, h=1):
        """
        Diebold-Mariano Test.
        Compares forecast errors e1 and e2.
        Loss differential d_t = e1^2 - e2^2 (using MSE loss).
        H0: Mean(d_t) = 0 (Equal predictive accuracy).
        """
        mask = ~np.isnan(y_true) & ~np.isnan(y_pred_1) & ~np.isnan(y_pred_2)
        e1 = y_true[mask] - y_pred_1[mask]
        e2 = y_true[mask] - y_pred_2[mask]
        
        if len(e1) < 3: return np.nan
        
        # Loss differential
        d = e1**2 - e2**2
        
        # Mean and standard error of d
        d_mean = np.mean(d)
        d_var = np.var(d, ddof=1)
        
        # Basic t-statistic (for h=1, no autocorrelation correction assumed for simplicity unless specified)
        # For h>1, a HAC estimator is strictly needed, but basic t-test is a standard proxy in intro courses.
        t_stat = d_mean / np.sqrt(d_var / len(d))
        
        # Two-sided p-value
        p_value = 2 * (1 - stats.t.cdf(abs(t_stat), df=len(d)-1))
        
        return p_value
    

# Example Usage
if __name__ == "__main__":
    # Test Data (Gasoline Sales)
    y_test = np.array([17, 21, 19, 23, 18, 16, 20, 18, 22, 20, 15, 22], dtype=float)
    fm = ForecastingMethods()
    
    # 1. Generate Forecasts (Simple + AR1)
    preds = {
        "Running Average": fm.running_average(y_test),
        "AR(1) (re-est)": fm.forecast_ar1_series(y_test, start_index=3, h=1, re_estimate=True)
    }
    
    # 2. Compare Methods
    df_comparison = fm.compare_forecasts(y_test, preds, start_index=3)
    print("Forecast Comparisons:\n", df_comparison)
    
    # 3. MA(1) Estimation
    mu_ma, theta_ma = fm.estimate_ma1(y_test)
    print(f"\nMA(1) Estimates: mu={mu_ma:.2f}, theta={theta_ma:.2f}")
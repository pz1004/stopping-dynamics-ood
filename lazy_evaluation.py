"""
lazy_evaluation.py
Lazy (early-exit) inference wrappers for tree ensembles with OOD statistics.

This module exposes `LazyRFClassifier` and `LazyGBMClassifier`, which wrap
scikit-learn ensembles to stop evaluation early and record trajectory-based
signals used for out-of-distribution (OOD) detection.
"""
import numpy as np
from scipy.stats import norm
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted, check_array
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from typing import Dict, Any, Tuple, List, Type

# Small constant to avoid divide-by-zero.
_EPSILON = 1e-9

class LazyRFClassifier(BaseEstimator, ClassifierMixin):
    """
    Lazy RandomForest wrapper with early-exit inference and OOD stats.
    Parameters
    ----------
    estimator : RandomForestClassifier
        A fitted instance of RandomForestClassifier.
    alpha_stop : float, default=0.95
        The confidence threshold for early stopping. A sample stops when the
        probability of its current leading class remaining the leader exceeds
        this value.
    t_min : int, default=10
        Minimum number of trees to evaluate before considering an early exit.
    block_size : int, default=10
        The number of trees to evaluate in each inference block.
    prior : float, default=1.0
        The Dirichlet prior for the vote counts, used in the stopping criterion.
    """
    def __init__(self, 
                 estimator: RandomForestClassifier,
                 alpha_stop: float = 0.95,
                 t_min: int = 10,
                 block_size: int = 10,
                 prior: float = 1.0):
        self.estimator = estimator
        self.alpha_stop = alpha_stop
        self.t_min = t_min
        self.block_size = block_size
        self.prior = prior

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LazyRFClassifier":
        """
        Validates the estimator is already fitted and caches metadata.
        Note: this wrapper does not train the model.
        Parameters
        ----------
        X : np.ndarray
            Ignored. Present for API compatibility.
        y : np.ndarray
            Ignored. Present for API compatibility.
        Returns
        -------
        LazyRFClassifier
            The fitted wrapper.
        """
        check_is_fitted(self.estimator, 'estimators_')
        self.n_classes_: int = self.estimator.n_classes_
        self.classes_: np.ndarray = self.estimator.classes_
        self.n_estimators: int = self.estimator.n_estimators
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts class labels for samples in X using lazy inference.
        Parameters
        ----------
        X : np.ndarray
            The input samples.
        Returns
        -------
        np.ndarray
            The predicted class labels.
        """
        return self.predict_with_ood_stats(X)['y_pred']

    def _initialize_buffers(self, n_samples: int, n_classes: int) -> Dict[str, np.ndarray]:
        """Allocates per-sample state used during lazy evaluation."""
        return {
            "final_preds": np.zeros(n_samples, dtype=int),
            "stopping_depths": np.full(n_samples, self.n_estimators, dtype=int),
            "flip_counts": np.zeros(n_samples, dtype=int),
            "max_probs": np.zeros(n_samples, dtype=float),
            "rho_stop": np.ones(n_samples, dtype=float),
            "vote_counts": np.zeros((n_samples, n_classes), dtype=int),
            "active_mask": np.ones(n_samples, dtype=bool),
            "previous_leaders": np.full(n_samples, -1, dtype=int),
            "sum_p": np.zeros((n_samples, n_classes), dtype=float),
            "sum_sq_norm": np.zeros(n_samples, dtype=float),
            "step_counts": np.zeros(n_samples, dtype=int),
        }

    def _calculate_stopping_criterion(self, 
                                      vote_counts_active: np.ndarray,
                                      current_leaders: np.ndarray,
                                      current_trees: int
                                      ) -> Tuple[np.ndarray, np.ndarray]:
        """Computes the stability probability (rho) and a stop mask."""
        n_active = vote_counts_active.shape[0]
        alphas = self.prior + vote_counts_active
        alpha_0 = alphas.sum(axis=1, keepdims=True)
        pis = alphas / alpha_0
        remaining_trees = self.n_estimators - current_trees

        if remaining_trees <= 0:
            return np.ones(n_active), np.ones(n_active, dtype=bool)

        var_scale = (remaining_trees * (alpha_0.flatten() + remaining_trees)) / (alpha_0.flatten() + 1)
        p_unstable = np.zeros(n_active)

        for c in range(self.n_classes_):
            is_competitor = (c != current_leaders)
            if not np.any(is_competitor):
                continue

            leader_counts = vote_counts_active[np.arange(n_active), current_leaders]
            diff_N = leader_counts - vote_counts_active[:, c]
            diff_pi = pis[np.arange(n_active), current_leaders] - pis[:, c]

            mu = diff_N + remaining_trees * diff_pi
            sum_pi = pis[np.arange(n_active), current_leaders] + pis[:, c]
            sigma2 = var_scale * (sum_pi - diff_pi**2)
            sigma = np.sqrt(np.maximum(sigma2, _EPSILON))

            z = -mu / sigma
            q = norm.cdf(z)
            p_unstable += np.where(is_competitor, q, 0.0)

        rhos = np.clip(1.0 - p_unstable, 0.0, 1.0)
        should_stop = (rhos >= self.alpha_stop) & (current_trees >= self.t_min)
        return rhos, should_stop


    def predict_with_ood_stats(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Performs lazy inference on X and records OOD-related trajectory stats.
        Parameters
        ----------
        X : np.ndarray
            The input samples of shape (n_samples, n_features).
        Returns
        -------
        Dict[str, np.ndarray]
            A dictionary containing the predictions and OOD statistics:
            - 'y_pred': Predicted class labels.
            - 'depths': Number of trees evaluated before stopping.
            - 'volatility': Trace of the covariance of provisional class-
                          probability vectors over the inference trajectory.
            - 'max_prob': The max probability of the final prediction.
            - 'rho_stop': The stopping confidence value.
            - 'flips': The number of times the leading class changed.
        """
        check_is_fitted(self.estimator, 'estimators_')
        X = check_array(X)
        n_samples, n_classes = X.shape[0], self.n_classes_

        buffers = self._initialize_buffers(n_samples, n_classes)
        vote_counts = buffers["vote_counts"]
        active_mask = buffers["active_mask"]
        previous_leaders = buffers["previous_leaders"]
        sum_p = buffers["sum_p"]
        sum_sq_norm = buffers["sum_sq_norm"]
        step_counts = buffers["step_counts"]

        steps = list(range(0, self.n_estimators, self.block_size))
        for t_start in steps:
            if not np.any(active_mask):
                break

            t_end = min(t_start + self.block_size, self.n_estimators)
            active_idx = np.where(active_mask)[0]

            # Accumulate votes for the next block of trees.
            for i in range(t_start, t_end):
                tree = self.estimator.estimators_[i]
                preds = tree.predict(X[active_idx].astype(np.float32))
                pred_idx = np.searchsorted(self.classes_, preds)
                np.add.at(vote_counts, (active_idx, pred_idx), 1)

            # Update trajectory statistics (flips, volatility).
            current_trees = t_end
            vote_counts_active = vote_counts[active_idx]
            current_leaders = np.argmax(vote_counts_active, axis=1)

            # Track leader changes across partial ensembles.
            flips_mask = (previous_leaders[active_idx] != -1) & \
                         (current_leaders != previous_leaders[active_idx])
            buffers["flip_counts"][active_idx[flips_mask]] += 1
            previous_leaders[active_idx] = current_leaders

            # Track running mean statistics for tr(Cov[p]) = E||p||^2 - ||Ep||^2.
            curr_probs = vote_counts_active / current_trees
            sum_p[active_idx] += curr_probs
            sum_sq_norm[active_idx] += np.sum(curr_probs**2, axis=1)
            step_counts[active_idx] += 1

            # Check stopping criterion for active samples.
            rhos, should_stop = self._calculate_stopping_criterion(
                vote_counts_active, current_leaders, current_trees
            )

            # Freeze outputs for samples that can stop now.
            stop_idx_local = np.where(should_stop)[0]
            if len(stop_idx_local) > 0:
                stop_idx_global = active_idx[stop_idx_local]
                buffers["final_preds"][stop_idx_global] = current_leaders[stop_idx_local]
                buffers["stopping_depths"][stop_idx_global] = current_trees
                buffers["rho_stop"][stop_idx_global] = rhos[stop_idx_local]

                probs_stop = vote_counts[stop_idx_global] / current_trees
                buffers["max_probs"][stop_idx_global] = np.max(probs_stop, axis=1)

                active_mask[stop_idx_global] = False

        # Finalize any remaining samples at full depth.
        if np.any(active_mask):
            rem_idx = np.where(active_mask)[0]
            probs_rem = vote_counts[rem_idx] / self.n_estimators
            buffers["final_preds"][rem_idx] = np.argmax(probs_rem, axis=1)
            buffers["max_probs"][rem_idx] = np.max(probs_rem, axis=1)
            buffers["rho_stop"][rem_idx] = 1.0  # Completed full run.

        # Convert running sums into tr(Cov[p]) over the provisional trajectory.
        mean_sq = sum_sq_norm / np.maximum(step_counts, 1)
        mean_p = sum_p / np.maximum(step_counts[:, None], 1)
        volatility = mean_sq - np.sum(mean_p**2, axis=1)

        return {
            'y_pred': self.classes_[buffers["final_preds"]],
            'depths': buffers["stopping_depths"],
            'volatility': volatility,
            'max_prob': buffers["max_probs"],
            'rho_stop': buffers["rho_stop"],
            'flips': buffers["flip_counts"]
        }


class LazyGBMClassifier(BaseEstimator, ClassifierMixin):
    """
    Lazy GradientBoosting wrapper with early-exit inference and OOD stats.
    Parameters
    ----------
    estimator : GradientBoostingClassifier
        A fitted instance of GradientBoostingClassifier.
    mode : {'near-lossless'}, default='near-lossless'
        The stopping criterion mode. Currently only 'near-lossless' is implemented.
    t_min : int, default=10
        Minimum number of stages to evaluate before considering an early exit.
    gamma : float, default=3.0
        The threshold for the near-lossless stopping condition. A higher
        gamma makes early stopping less likely.
    check_every : int, default=1
        Number of boosting stages to accumulate before checking the stopping
        criterion and recording trajectory statistics.
    """
    def __init__(self, 
                 estimator: GradientBoostingClassifier,
                 mode: str = 'near-lossless',
                 t_min: int = 10,
                 gamma: float = 3.0,
                 check_every: int = 1):
        self.estimator = estimator
        self.mode = mode
        self.t_min = t_min
        self.gamma = gamma
        self.check_every = check_every

    def fit(self, X: np.ndarray, y: np.ndarray = None) -> "LazyGBMClassifier":
        """
        Verifies the estimator is fitted and precomputes stopping bounds.
        Parameters
        ----------
        X : np.ndarray
            Ignored. Present for API compatibility.
        y : np.ndarray, optional
            Ignored. Present for API compatibility.
        Returns
        -------
        LazyGBMClassifier
            The fitted wrapper.
        """
        check_is_fitted(self.estimator, 'estimators_')
        self.n_classes_: int = self.estimator.n_classes_
        self.classes_: np.ndarray = self.estimator.classes_
        self.n_estimators: int = self.estimator.n_estimators
        self.check_every = int(max(1, self.check_every))
        lr = self.estimator.learning_rate

        # Precompute per-stage bounds used by the near-lossless stopping test.
        w_vec = []
        for t in range(self.n_estimators):
            w_t = 0.0
            for k in range(self.estimator.estimators_.shape[1]):
                tree = self.estimator.estimators_[t, k].tree_
                leaves = tree.value[tree.children_left == -1]
                max_val = np.max(np.abs(leaves)) if leaves.size > 0 else 0
                w_t = max(w_t, max_val * lr)
            w_vec.append(w_t)
        self.w_vec = np.array(w_vec)

        self.R_vec = np.zeros(self.n_estimators)
        self.V_vec = np.zeros(self.n_estimators)
        curr_R, curr_V = 0.0, 0.0
        for t in range(self.n_estimators - 1, -1, -1):
            self.R_vec[t] = curr_R 
            self.V_vec[t] = 4 * curr_V 
            curr_R += self.w_vec[t]
            curr_V += self.w_vec[t]**2
            
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts class labels for samples in X using lazy GBM inference.
        Parameters
        ----------
        X : np.ndarray
            The input samples.
        Returns
        -------
        np.ndarray
            The predicted class labels.
        """
        return self.predict_with_ood_stats(X)['y_pred']

    def _initialize_buffers(self, n_samples: int, n_classes: int) -> Dict[str, np.ndarray]:
        """Allocates per-sample state used during lazy evaluation."""
        return {
            "final_preds": np.zeros(n_samples, dtype=int),
            "stopping_depths": np.full(n_samples, self.n_estimators, dtype=int),
            "flip_counts": np.zeros(n_samples, dtype=int),
            "max_probs": np.zeros(n_samples, dtype=float),
            "rho_stop": np.ones(n_samples, dtype=float),
            "active_mask": np.ones(n_samples, dtype=bool),
            "previous_leaders": np.full(n_samples, -1, dtype=int),
            "sum_p": np.zeros((n_samples, n_classes), dtype=float),
            "sum_sq_norm": np.zeros(n_samples, dtype=float),
            "step_counts": np.zeros(n_samples, dtype=int),
        }

    def _get_initial_scores(self, X: np.ndarray) -> np.ndarray:
        """Gets the initial score matrix from the GBM init estimator."""
        n_samples = X.shape[0]
        n_classes = self.n_classes_

        if hasattr(self.estimator.init_, 'predict_log_proba'):
            F = self.estimator.init_.predict_log_proba(X)
        elif hasattr(self.estimator.init_, 'predict'):
            init_preds = self.estimator.init_.predict(X)
            F = init_preds.reshape(-1, 1) if init_preds.ndim == 1 else init_preds
        else:
            F = np.zeros((n_samples, 1 if n_classes == 2 else n_classes))

        # Align shapes for binary vs multiclass output.
        if n_classes == 2 and F.shape[1] == 1:
            F = np.hstack([-F, F])
        return F

    def predict_with_ood_stats(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Performs lazy inference on X and records OOD-related trajectory stats.
        Parameters
        ----------
        X : np.ndarray
            The input samples of shape (n_samples, n_features).
        Returns
        -------
        Dict[str, np.ndarray]
            A dictionary containing predictions and OOD statistics, including
            'y_pred', 'depths', 'volatility', 'max_prob', 'rho_stop', 'flips'.
        """
        check_is_fitted(self, 'R_vec')
        X = check_array(X)
        n_samples, n_classes = X.shape[0], self.n_classes_

        F = self._get_initial_scores(X)
        buffers = self._initialize_buffers(n_samples, n_classes)
        active_mask = buffers["active_mask"]
        previous_leaders = buffers["previous_leaders"]
        sum_p, sum_sq_norm, step_counts = buffers["sum_p"], buffers["sum_sq_norm"], buffers["step_counts"]

        steps = list(range(0, self.n_estimators, self.check_every))
        for t_start in steps:
            if not np.any(active_mask):
                break

            t_end = min(t_start + self.check_every, self.n_estimators)
            active_idx = np.where(active_mask)[0]
            X_active = X[active_idx]

            # Update logits for the current block of boosting stages.
            for t in range(t_start, t_end):
                stage_contrib = np.zeros((len(active_idx), n_classes))
                if n_classes == 2:
                    tree = self.estimator.estimators_[t, 0]
                    pred = tree.predict(X_active) * self.estimator.learning_rate
                    stage_contrib[:, 1] = pred
                    stage_contrib[:, 0] = -pred
                else:
                    for k in range(n_classes):
                        tree = self.estimator.estimators_[t, k]
                        stage_contrib[:, k] = tree.predict(X_active) * self.estimator.learning_rate
                F[active_idx] += stage_contrib

            # Update trajectory statistics (flips, volatility).
            F_active = F[active_idx]
            curr_leaders = np.argmax(F_active, axis=1)

            # Track leader changes across partial ensembles.
            flips_mask = (previous_leaders[active_idx] != -1) & \
                         (curr_leaders != previous_leaders[active_idx])
            buffers["flip_counts"][active_idx[flips_mask]] += 1
            previous_leaders[active_idx] = curr_leaders

            # Track running mean statistics for tr(Cov[p]) = E||p||^2 - ||Ep||^2.
            curr_probs = softmax(F_active, axis=1)
            sum_p[active_idx] += curr_probs
            sum_sq_norm[active_idx] += np.sum(curr_probs**2, axis=1)
            step_counts[active_idx] += 1
            
            # Compute margins and apply near-lossless stopping rule.
            v_part = np.partition(F_active, -2, axis=1)
            margins = v_part[:, -1] - v_part[:, -2]
            last_stage = t_end - 1

            lossless_stop = (margins > 2 * self.R_vec[last_stage])
            can_stop = lossless_stop

            if self.mode == 'near-lossless' and self.V_vec[last_stage] > _EPSILON:
                score = (margins**2) / (2 * self.V_vec[last_stage])
                can_stop |= (score >= self.gamma)
                # Map the near-lossless score to a [0, 1] stopping-confidence surrogate.
                rho_tilde = 1.0 - np.exp(-score)
            else:
                rho_tilde = np.zeros_like(margins, dtype=float)

            # Treat lossless condition as full confidence.
            rho_tilde = np.where(lossless_stop, 1.0, rho_tilde)
                
            if t_end < self.t_min:
                can_stop[:] = False
                
            # Freeze outputs for samples that can stop now.
            stop_idx_local = np.where(can_stop)[0]
            if len(stop_idx_local) > 0:
                stop_idx_global = active_idx[stop_idx_local]
                buffers["final_preds"][stop_idx_global] = curr_leaders[stop_idx_local]
                buffers["stopping_depths"][stop_idx_global] = t_end
                buffers["rho_stop"][stop_idx_global] = rho_tilde[stop_idx_local]
                
                probs_stop = softmax(F[stop_idx_global], axis=1)
                buffers["max_probs"][stop_idx_global] = np.max(probs_stop, axis=1)

                active_mask[stop_idx_global] = False

        # Finalize any remaining samples at full depth.
        if np.any(active_mask):
            rem_idx = np.where(active_mask)[0]
            probs_rem = softmax(F[rem_idx], axis=1)
            buffers["final_preds"][rem_idx] = np.argmax(probs_rem, axis=1)
            buffers["max_probs"][rem_idx] = np.max(probs_rem, axis=1)
            
        # Convert running sums into tr(Cov[p]) over the provisional trajectory.
        mean_sq = sum_sq_norm / np.maximum(step_counts, 1)
        mean_p = sum_p / np.maximum(step_counts[:, None], 1)
        volatility = mean_sq - np.sum(mean_p**2, axis=1)

        return {
            'y_pred': self.classes_[buffers["final_preds"]],
            'depths': buffers["stopping_depths"],
            'volatility': volatility,
            'max_prob': buffers["max_probs"],
            'rho_stop': buffers["rho_stop"],
            'flips': buffers["flip_counts"]
        }

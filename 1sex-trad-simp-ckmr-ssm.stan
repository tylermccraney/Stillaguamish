// 1sex-trad-simp-ckmr-ssm.stan
// One-Sex Carcass-Only Shared-Age State-Space Stan Model

functions {
  real hyper_cont_lpmf(int R, real N_tot, int C_mark, int M_draw) {
    real log_choose_M_R = lchoose(M_draw, R);
    real log_choose_NM_CR = lgamma(N_tot - M_draw + 1) - lgamma(C_mark - R + 1) - lgamma(N_tot - M_draw - C_mark + R + 1);
    real log_choose_N_C = lgamma(N_tot + 1) - lgamma(C_mark + 1) - lgamma(N_tot - C_mark + 1);
    return log_choose_M_R + log_choose_NM_CR - log_choose_N_C;
  }

  int safe_hyper_rng(int K, int M, int U) {
    int m_rem = M;
    int u_rem = U;
    int hits = 0;
    if (K <= 0 || M <= 0) return 0;
    if (K >= M + U) return M;
    for (k in 1:K) {
      real p = (m_rem * 1.0) / (m_rem + u_rem);
      if (bernoulli_rng(p) == 1) {
        hits += 1;
        m_rem -= 1;
      } else {
        u_rem -= 1;
      }
    }
    return hits;
  }
}

data {
  int<lower=1> T;                  // Number of calendar years
  int<lower=1> A;                  // Number of return age classes (4 with plus-group)
  array[A] int<lower=1> ages;      // Return ages, e.g., {2, 3, 4, 5}
  int<lower=1> max_age;            // Maximum return age, e.g., 5

  // Carcass + offspring CKMR counts per calendar year t (-9 for missing years)
  array[T] int C;                  // Unique parents inferred from offspring
  array[T] int M;                  // Genotyped carcasses
  array[T] int R;                  // Carcass parent-offspring matches

  // Observed age counts from sampled carcasses (last column = plus-group)
  array[T, A] int<lower=0> age_obs;
}

transformed data {
  array[T] real U;
  for (t in 1:T) {
    U[t] = (R[t] >= 0 && M[t] > 0) ? (C[t] - R[t] + M[t]) : 0;
  }
}

parameters {
  // Unconstrained log unobserved spawners (replaces hard <upper=15> wall)
  vector[T] log_mu;

  // Ricker stock-recruitment parameters
  real log_alpha;
  real<lower=0> beta_scaled;       // Density dependence per 1,000 spawners
  real<lower=0> sigma_proc;

  // Initial log spawner size prior hyperparameters (years 1..max_age)
  real mu_log_init;
  real<lower=0> sigma_log_init;

  // Shared 4-class age-at-return proportions (last element = plus-group)
  simplex[A] p_age;
}

transformed parameters {
  vector<lower=0>[T] mu = exp(log_mu);
  vector<lower=0>[T] N;
  vector[T] log_Recruits_expected;
  vector[T] log_N_expected;

  for (t in 1:T) {
    N[t] = U[t] + mu[t];
    log_Recruits_expected[t] = log(N[t]) + log_alpha - beta_scaled * (N[t] / 1000.0);
  }

  for (t in 1:max_age) {
    log_N_expected[t] = mu_log_init;
  }
  for (t in (max_age + 1):T) {
    vector[A] log_cohort_returns;
    for (a in 1:A) {
      int brood_yr = t - ages[a];
      log_cohort_returns[a] = log_Recruits_expected[brood_yr] + log(p_age[a]);
    }
    log_N_expected[t] = log_sum_exp(log_cohort_returns);
  }
}

model {
  // --- Priors ---
  log_mu ~ normal(7.0, 2.5);             // Smooth upper-tail regularization on log(mu)
  log_alpha ~ normal(1.5, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc ~ exponential(4.0);

  mu_log_init ~ normal(8, 2);
  sigma_log_init ~ exponential(2.0);

  // 4-class Chinook age prior matching empirical proportions (~9%, 42%, 45%, 3%)
  p_age ~ dirichlet([1.0, 4.0, 4.5, 0.5]');

  // --- Process Model & Jacobian ---
  for (t in 1:T) {
    if (t <= max_age) {
      log(N[t]) ~ normal(mu_log_init, sigma_log_init);
    } else {
      log(N[t]) ~ normal(log_N_expected[t], sigma_proc);
    }
    target += log_mu[t] - log(N[t]);
  }

  // --- Observation Model ---
  for (t in 1:T) {
    if (R[t] >= 0 && M[t] > 0) {
      target += hyper_cont_lpmf(R[t] | N[t], C[t], M[t]);
    }

    if (sum(age_obs[t]) > 0 && t > max_age) {
      vector[A] log_q_cal;
      for (a in 1:A) {
        int brood_yr = t - ages[a];
        log_q_cal[a] = log_Recruits_expected[brood_yr] + log(p_age[a]);
      }
      age_obs[t] ~ multinomial(softmax(log_q_cal));
    }
  }
}

generated quantities {
  vector[T] log_lik;
  array[T] int R_rep;

  for (t in 1:T) {
    if (R[t] >= 0 && M[t] > 0) {
      log_lik[t] = hyper_cont_lpmf(R[t] | N[t], C[t], M[t]);
      int unmark = max({0, M[t] - C[t], to_int(round(N[t] - C[t]))});
      R_rep[t] = safe_hyper_rng(M[t], C[t], unmark);
    } else {
      log_lik[t] = 0;
      R_rep[t] = -9;
    }
  }
}

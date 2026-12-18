// 1sex-trad-full-ckmr-ssm.stan
// One-Sex Carcass-Only Full-Age State-Space Stan Model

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
  int<lower=1> A;                  // Number of return age classes (e.g., 3)
  array[A] int<lower=1> ages;      // Return ages, e.g., {3, 4, 5}
  int<lower=1> max_age;            // Maximum return age, e.g., 5

  // Carcass + offspring CKMR counts per calendar year t (-9 for missing years)
  array[T] int C;                  // Unique parents inferred from offspring
  array[T] int M;                  // Genotyped carcasses
  array[T] int R;                  // Carcass parent-offspring matches

  // Observed age counts from sampled carcasses in year t (set row to 0s if unavailable)
  array[T, A] int<lower=0> age_obs;
}

transformed data {
  array[T] real U;
  for (t in 1:T) {
    U[t] = (R[t] >= 0 && M[t] > 0) ? (C[t] - R[t] + M[t]) : 0;
  }
}

parameters {
  // Unobserved spawners on log scale (guarantees N > U smoothly everywhere)
  vector<upper=15>[T] log_mu;

  // Ricker stock-recruitment parameters
  real log_alpha;
  real<lower=0> beta_scaled;       // Density dependence per 1,000 spawners
  real<lower=0> sigma_proc;

  // Initial log spawner size prior hyperparameters (years 1..max_age)
  real mu_log_init;
  real<lower=0> sigma_log_init;

  // Hierarchical time-varying age-at-return parameters (logit-normal across cohorts)
  vector[A - 1] mu_age_logit;      // Mean log-odds relative to reference age (age 5)
  real<lower=0> sigma_age;         // Inter-annual cohort variation in maturation
  matrix[T, A - 1] z_age;          // Non-centered cohort deviations
}

transformed parameters {
  vector<lower=0>[T] mu = exp(log_mu);
  vector<lower=0>[T] N;
  vector[T] log_Recruits_expected;
  vector[T] log_N_expected;
  array[T] simplex[A] p_age;
  simplex[A] p_age_mean;

  // 1. Population-mean age simplex (used for initialization years 1..max_age)
  {
    vector[A] eta_mean;
    eta_mean[1:(A - 1)] = mu_age_logit;
    eta_mean[A] = 0.0;
    p_age_mean = softmax(eta_mean);
  }

  // 2. Cohort-specific age-at-return proportions
  for (t in 1:T) {
    vector[A] eta_age;
    eta_age[1:(A - 1)] = mu_age_logit + sigma_age * to_vector(z_age[t]);
    eta_age[A] = 0.0;
    p_age[t] = softmax(eta_age);
  }

  // 3. Spawners and log Ricker recruitment
  for (t in 1:T) {
    N[t] = U[t] + mu[t];
    log_Recruits_expected[t] = log(N[t]) + log_alpha - beta_scaled * (N[t] / 1000.0);
  }

  // 4. Expected returning spawners via log_sum_exp
  for (t in 1:max_age) {
    log_N_expected[t] = mu_log_init;
  }
  for (t in (max_age + 1):T) {
    vector[A] log_cohort_returns;
    for (a in 1:A) {
      int brood_yr = t - ages[a];
      log_cohort_returns[a] = log_Recruits_expected[brood_yr] + log(p_age[brood_yr][a]);
    }
    log_N_expected[t] = log_sum_exp(log_cohort_returns);
  }
}

model {
  // --- Priors (with exponential regularization on scale/rate parameters) ---
  log_alpha ~ normal(1.5, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc ~ exponential(4.0);

  mu_log_init ~ normal(8, 2);
  sigma_log_init ~ exponential(2.0);

  // Centered around Chinook baseline (~35% age-3, ~55% age-4, ~10% age-5)
  mu_age_logit ~ normal([1.25, 1.70]', 0.75);
  sigma_age ~ exponential(3.0);      // Mean SD = 0.33 on logit scale
  to_vector(z_age) ~ std_normal();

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

    // Utilize ALL rows of age_obs (including initialization years 1..max_age)
    if (sum(age_obs[t]) > 0) {
      if (t <= max_age) {
        age_obs[t] ~ multinomial(p_age_mean);
      } else {
        vector[A] log_q_cal;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_q_cal[a] = log_Recruits_expected[brood_yr] + log(p_age[brood_yr][a]);
        }
        age_obs[t] ~ multinomial(softmax(log_q_cal));
      }
    }
  }
}

generated quantities {
  vector[T] log_lik;
  array[T] int R_rep;
  array[T, A] int age_rep;

  for (t in 1:T) {
    // CKMR log-likelihood & posterior predictive check
    if (R[t] >= 0 && M[t] > 0) {
      log_lik[t] = hyper_cont_lpmf(R[t] | N[t], C[t], M[t]);
      int unmark = max({0, M[t] - C[t], to_int(round(N[t] - C[t]))});
      R_rep[t] = safe_hyper_rng(M[t], C[t], unmark);
    } else {
      log_lik[t] = 0;
      R_rep[t] = -9;
    }

    // Age composition posterior predictive check
    int n_aged = sum(age_obs[t]);
    if (n_aged > 0) {
      if (t <= max_age) {
        age_rep[t] = multinomial_rng(p_age_mean, n_aged);
      } else {
        vector[A] log_q_cal;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_q_cal[a] = log_Recruits_expected[brood_yr] + log(p_age[brood_yr][a]);
        }
        age_rep[t] = multinomial_rng(softmax(log_q_cal), n_aged);
      }
    } else {
      age_rep[t] = rep_array(0, A);
    }
  }
}







// --- R script ---
// U_init <- ifelse(dat$M > 0, dat$C - dat$R + dat$M, 0)
// 
// init_fun <- function() {
//   list(
//     log_mu         = log(pmax(U_init, 10)),
//     log_alpha      = 1.5,
//     beta_scaled    = 0.2,
//     sigma_proc     = 0.25,
//     mu_log_init    = log(mean(U_init[U_init > 0]) * 2),
//     sigma_log_init = 0.5,
//     mu_age_logit   = c(1.25, 1.70),
//     sigma_age      = 0.15,
//     z_age          = matrix(0, nrow = nrow(dat), ncol = 2)
//   )
// }

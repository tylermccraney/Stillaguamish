// 1sex-drop-simp-ckmr-issm-z.stan
// Non-Centered One-Sex Carcass+Migrant Shared-Age Integrated State Space Model

functions {
  real hyper_cont_lpmf(int R, real N_tot, int C_mark, int M_draw) {
    // Domain boundary: total population must be at least unique marked individuals
    real min_N = C_mark + M_draw - R;
    if (N_tot <= min_N) {
      return negative_infinity();
    }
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
  int<lower=1> A;                  // Number of return age classes
  array[A] int<lower=1> ages;      // Return ages
  int<lower=1> max_age;            // Maximum return age

  // CKMR & MR counts per calendar year t (-9 for missing years)
  array[T] int C;                  // Unique parents inferred from offspring
  array[T] int Mc;                 // Genotyped carcasses
  array[T] int Rc;                 // Carcass POPs
  array[T] int Mm;                 // Genotyped migrants
  array[T] int Rm;                 // Migrant POPs
  array[T] int R_cm;               // Migrants recovered as carcasses

  // Observed age counts from sampled adults in year t (set row to 0s if unavailable)
  array[T, A] int<lower=0> age_obs;
}

parameters {
  // Non-centered process & initial state deviations
  vector[T] z_proc;

  // Pre-spawn survival parameters (non-centered on logit scale)
  real mu_logit_s;
  real<lower=0> sigma_logit_s;
  vector[T] z_logit_s;

  // Ricker stock-recruitment parameters
  real log_alpha;
  real<lower=0> beta_scaled;
  real<lower=0> sigma_proc;

  // Initial log run size prior hyperparameters (years 1..max_age)
  real mu_log_init;
  real<lower=0> sigma_log_init;

  // Shared age-at-return proportions across cohorts
  simplex[A] p_age;
}

transformed parameters {
  vector<lower=0>[T] N_run;
  vector<lower=0>[T] N_spawn;
  vector<lower=0, upper=1>[T] s;
  vector[T] log_Recruits_expected;
  vector[T] log_N_run_expected;
  matrix[T, A] log_cohort_returns = rep_matrix(0, T, A);

  // 1. Initial years (1..max_age)
  for (t in 1:max_age) {
    log_N_run_expected[t] = mu_log_init;
    real log_N_run_t = mu_log_init + sigma_log_init * z_proc[t];
    N_run[t] = exp(log_N_run_t);

    s[t] = inv_logit(mu_logit_s + sigma_logit_s * z_logit_s[t]);
    N_spawn[t] = N_run[t] * s[t];

    log_Recruits_expected[t] = log(N_spawn[t]) + log_alpha - beta_scaled * (N_spawn[t] / 1000.0);
  }

  // 2. Dynamic years ((max_age + 1)..T)
  for (t in (max_age + 1):T) {
    for (a in 1:A) {
      int brood_yr = t - ages[a];
      log_cohort_returns[t, a] = log_Recruits_expected[brood_yr] + log(p_age[a]);
    }
    log_N_run_expected[t] = log_sum_exp(log_cohort_returns[t]);

    real log_N_run_t = log_N_run_expected[t] + sigma_proc * z_proc[t];
    N_run[t] = exp(log_N_run_t);

    s[t] = inv_logit(mu_logit_s + sigma_logit_s * z_logit_s[t]);
    N_spawn[t] = N_run[t] * s[t];

    log_Recruits_expected[t] = log(N_spawn[t]) + log_alpha - beta_scaled * (N_spawn[t] / 1000.0);
  }
}

model {
  // Priors
  log_alpha ~ normal(1.5, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc ~ exponential(6.5);

  mu_log_init ~ normal(8, 1);
  sigma_log_init ~ exponential(3.0);

  mu_logit_s ~ normal(2.0, 1.0);
  sigma_logit_s ~ exponential(3.5);

  p_age ~ dirichlet([1.0, 4.0, 4.5, 0.5]');

  // Non-centered latent states
  z_proc ~ std_normal();
  z_logit_s ~ std_normal();

  // Integrated observation model
  for (t in 1:T) {
    // 1. Carcass CKMR
    if (C[t] > 0 && Rc[t] >= 0 && Mc[t] > 0) {
      target += hyper_cont_lpmf(Rc[t] | N_spawn[t], C[t], Mc[t]);
    }

    // 2. Migrating CKMR
    if (C[t] > 0 && Rm[t] >= 0 && Mm[t] > 0) {
      target += hyper_cont_lpmf(Rm[t] | N_run[t], C[t], Mm[t]);
    }

    // 3. Within-season migrant-to-carcass Mark-Recapture
    if (R_cm[t] >= 0 && Mm[t] > 0 && Mc[t] > 0) {
      target += hyper_cont_lpmf(R_cm[t] | N_run[t], Mm[t], Mc[t]);
    }

    // 4. Age composition (reusing log_cohort_returns from transformed parameters)
    if (sum(age_obs[t]) > 0 && t > max_age) {
      age_obs[t] ~ multinomial(softmax(log_cohort_returns[t]'));
    }
  }
}

generated quantities {
  vector[T] log_lik;
  array[T] int Rc_rep;
  array[T] int Rm_rep;
  array[T] int Rcm_rep;

  for (t in 1:T) {
    log_lik[t] = 0;

    if (C[t] > 0 && Rc[t] >= 0 && Mc[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(Rc[t] | N_spawn[t], C[t], Mc[t]);
      int unmark_c = max({0, Mc[t] - C[t], to_int(round(N_spawn[t] - C[t]))});
      Rc_rep[t] = safe_hyper_rng(Mc[t], C[t], unmark_c);
    } else {
      Rc_rep[t] = -9;
    }

    if (C[t] > 0 && Rm[t] >= 0 && Mm[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(Rm[t] | N_run[t], C[t], Mm[t]);
      int unmark_m = max({0, Mm[t] - C[t], to_int(round(N_run[t] - C[t]))});
      Rm_rep[t] = safe_hyper_rng(Mm[t], C[t], unmark_m);
    } else {
      Rm_rep[t] = -9;
    }

    if (R_cm[t] >= 0 && Mm[t] > 0 && Mc[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(R_cm[t] | N_run[t], Mm[t], Mc[t]);
      int unmark_cm = max({0, Mc[t] - Mm[t], to_int(round(N_run[t] - Mm[t]))});
      Rcm_rep[t] = safe_hyper_rng(Mc[t], Mm[t], unmark_cm);
    } else {
      Rcm_rep[t] = -9;
    }

    if (sum(age_obs[t]) > 0 && t > max_age) {
      log_lik[t] += multinomial_lpmf(age_obs[t] | softmax(log_cohort_returns[t]'));
    }
  }
}

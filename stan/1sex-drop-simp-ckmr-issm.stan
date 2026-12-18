// 1sex-drop-simp-ckmr-issm.stan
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
  int<lower=1> A;                  // Number of return age classes (e.g., 4 with plus-group)
  array[A] int<lower=1> ages;      // Return ages, e.g., {2, 3, 4, 5}
  int<lower=1> max_age;            // Maximum return age, e.g., 5

  // CKMR & Mark-Recapture counts per calendar year t (-9 for missing years)
  array[T] int C;                  // Unique parents inferred from offspring
  array[T] int Mc;                 // Genotyped carcasses
  array[T] int Rc;                 // Carcass parent-offspring CKMR matches
  array[T] int Mm;                 // Genotyped migrating adults
  array[T] int Rm;                 // Migrating parent-offspring CKMR matches
  array[T] int R_cm;               // Migrating adults recovered as carcasses (cis-generational GMR)

  // Observed age counts from sampled adults in year t (set row to 0s if unavailable)
  array[T, A] int<lower=0> age_obs;
}

transformed data {
  array[T] real U_spawn;
  array[T] real U_mig;

  for (t in 1:T) {
    // Minimum unique spawners known from carcass CKMR
    U_spawn[t] = (C[t] > 0 && Rc[t] >= 0 && Mc[t] > 0) ? (C[t] - Rc[t] + Mc[t]) : 0;

    // Minimum unique run members known from migrating CKMR and/or migrator-carcass MR
    real u_ckmr_mig = (C[t] > 0 && Rm[t] >= 0 && Mm[t] > 0) ? (C[t] - Rm[t] + Mm[t]) : 0;
    real u_mr_cm    = (R_cm[t] >= 0 && Mm[t] > 0 && Mc[t] > 0) ? (Mm[t] - R_cm[t] + Mc[t]) : 0;
    U_mig[t]        = fmax(u_ckmr_mig, u_mr_cm);
  }
}

parameters {
  // Unconstrained log unobserved spawners
  vector[T] log_mu_spawn;

  // Pre-spawn survival parameters (hierarchical on logit scale)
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
  vector<lower=0>[T] mu_spawn = exp(log_mu_spawn);
  vector<lower=0>[T] N_spawn;
  vector<lower=0>[T] N_run;
  vector<lower=0, upper=1>[T] s;
  vector[T] log_Recruits_expected;
  vector[T] log_N_run_expected;

  for (t in 1:T) {
    N_spawn[t] = U_spawn[t] + mu_spawn[t];

    // Uncoupled pre-spawn survival
    s[t] = inv_logit(mu_logit_s + sigma_logit_s * z_logit_s[t]);

    // Smoothly enforce N_run[t] > U_mig[t]
    real N_run_raw = N_spawn[t] / s[t];
    if (U_mig[t] > 0) {
      N_run[t] = U_mig[t] + log1p_exp(N_run_raw - U_mig[t]);
    } else {
      N_run[t] = N_run_raw;
    }

    log_Recruits_expected[t] = log(N_spawn[t]) + log_alpha - beta_scaled * (N_spawn[t] / 1000.0);
  }

  for (t in 1:max_age) {
    log_N_run_expected[t] = mu_log_init;
  }
  for (t in (max_age + 1):T) {
    vector[A] log_cohort_returns;
    for (a in 1:A) {
      int brood_yr = t - ages[a];
      log_cohort_returns[a] = log_Recruits_expected[brood_yr] + log(p_age[a]);
    }
    log_N_run_expected[t] = log_sum_exp(log_cohort_returns);
  }
}

model {
  // --- Priors (with exponential regularization on scale/rate parameters) ---
  log_alpha ~ normal(1.5, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc ~ exponential(4.0);

  mu_log_init ~ normal(8, 2);
  sigma_log_init ~ normal(0.5, 0.25);

  mu_logit_s ~ normal(1.5, 1.0);
  sigma_logit_s ~ exponential(5.0);
  z_logit_s ~ std_normal();

  p_age ~ dirichlet([1.2, 3.5, 4.9, 0.4]');

  // --- Process Model & Jacobian ---
  for (t in 1:T) {
    if (t <= max_age) {
      log(N_run[t]) ~ normal(mu_log_init, sigma_log_init);
    } else {
      log(N_run[t]) ~ normal(log_N_run_expected[t], sigma_proc);
    }
    target += log_mu_spawn[t] - log(N_spawn[t]);
  }

  // --- Integrated Observation Model (CKMR + Migrator-Carcass MR + Age) ---
  for (t in 1:T) {
    // 1. Carcass CKMR (requires smolts + carcasses)
    if (C[t] > 0 && Rc[t] >= 0 && Mc[t] > 0) {
      target += hyper_cont_lpmf(Rc[t] | N_spawn[t], C[t], Mc[t]);
    }

    // 2. Migrating CKMR (requires smolts + migrators)
    if (C[t] > 0 && Rm[t] >= 0 && Mm[t] > 0) {
      target += hyper_cont_lpmf(Rm[t] | N_run[t], C[t], Mm[t]);
    }

    // 3. Within-season Migrator-to-Carcass Mark-Recapture (works WITH OR WITHOUT smolts)
    if (R_cm[t] >= 0 && Mm[t] > 0 && Mc[t] > 0) {
      target += hyper_cont_lpmf(R_cm[t] | N_run[t], Mm[t], Mc[t]);
    }

    // 4. Age composition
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
  }
}


// # Count unique individuals appearing in BOTH the migrator table and carcass table per year
// R_cm_vec <- sapply(dat$BY, function(yr) {
//   migs_yr <- meta_df$sample_id[meta_df$stage=="migrator" & meta_df$spawn_year==yr]
//   carc_yr <- meta_df$sample_id[meta_df$stage=="carcass"  & meta_df$spawn_year==yr]
//   if (length(migs_yr)==0 || length(carc_yr)==0) return(-9L)
//   length(intersect(migs_yr, carc_yr))
// })
// 
// stan_data$R_cm <- as.integer(R_cm_vec)

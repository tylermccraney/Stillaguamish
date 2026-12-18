// 2sex-trad-full-ckmr-ssm.stan
// Two-Sex Carcass-Only Full-Age State-Space Stan Model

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

  // Female carcass + offspring CKMR counts (-9 for missing years)
  array[T] int Cf;                 // Unique mothers inferred from offspring
  array[T] int Mcf;                // Genotyped female carcasses
  array[T] int Rcf;                // Female carcass parent-offspring matches

  // Male carcass + offspring CKMR counts (-9 for missing years)
  array[T] int Cm;                 // Unique fathers inferred from offspring
  array[T] int Mcm;                // Genotyped male carcasses
  array[T] int Rcm;                // Male carcass parent-offspring matches

  // Sex-specific observed age counts from carcasses (set row to 0s if unavailable)
  array[T, A] int<lower=0> age_obs_f;
  array[T, A] int<lower=0> age_obs_m;
}

transformed data {
  array[T] real U_f;
  array[T] real U_m;
  for (t in 1:T) {
    U_f[t] = (Rcf[t] >= 0 && Mcf[t] > 0) ? (Cf[t] - Rcf[t] + Mcf[t]) : 0;
    U_m[t] = (Rcm[t] >= 0 && Mcm[t] > 0) ? (Cm[t] - Rcm[t] + Mcm[t]) : 0;
  }
}

parameters {
  // Unobserved female & male spawners on log scale (guarantees N > U smoothly)
  vector<upper=15>[T] log_mu_f;
  vector<upper=15>[T] log_mu_m;

  // Female-driven Ricker stock-recruitment parameters
  real log_alpha;
  real<lower=0> beta_scaled;       // Density dependence per 1,000 female spawners
  real<lower=0> sigma_proc_f;
  real<lower=0> sigma_proc_m;

  // Primary cohort sex ratio (proportion female at recruitment)
  real<lower=0, upper=1> phi_female;

  // Initial log spawner size prior hyperparameters (years 1..max_age)
  real mu_log_init_f;
  real mu_log_init_m;
  real<lower=0> sigma_log_init;

  // Hierarchical sex-specific age-at-return parameters (logit-normal across cohorts)
  vector[A - 1] mu_age_logit_f;    // Mean female age log-odds relative to age 5
  real<lower=0> sigma_age_f;
  matrix[T, A - 1] z_age_f;

  vector[A - 1] mu_age_logit_m;    // Mean male age log-odds relative to age 5
  real<lower=0> sigma_age_m;
  matrix[T, A - 1] z_age_m;
}

transformed parameters {
  vector<lower=0>[T] mu_f = exp(log_mu_f);
  vector<lower=0>[T] mu_m = exp(log_mu_m);

  vector<lower=0>[T] N_f;
  vector<lower=0>[T] N_m;

  vector[T] log_Recruits_expected;
  vector[T] log_N_exp_f;
  vector[T] log_N_exp_m;

  array[T] simplex[A] p_age_f;
  array[T] simplex[A] p_age_m;
  simplex[A] p_age_mean_f;
  simplex[A] p_age_mean_m;

  // 1. Population-mean age simplices (used for initialization years 1..max_age)
  {
    vector[A] eta_mf;
    vector[A] eta_mm;
    eta_mf[1:(A - 1)] = mu_age_logit_f;
    eta_mf[A] = 0.0;
    p_age_mean_f = softmax(eta_mf);

    eta_mm[1:(A - 1)] = mu_age_logit_m;
    eta_mm[A] = 0.0;
    p_age_mean_m = softmax(eta_mm);
  }

  // 2. Cohort-specific age-at-return proportions by sex
  for (t in 1:T) {
    vector[A] eta_f;
    vector[A] eta_m;
    eta_f[1:(A - 1)] = mu_age_logit_f + sigma_age_f * to_vector(z_age_f[t]);
    eta_f[A] = 0.0;
    p_age_f[t] = softmax(eta_f);

    eta_m[1:(A - 1)] = mu_age_logit_m + sigma_age_m * to_vector(z_age_m[t]);
    eta_m[A] = 0.0;
    p_age_m[t] = softmax(eta_m);
  }

  // 3. Spawners and log female-driven Ricker recruitment
  for (t in 1:T) {
    N_f[t] = U_f[t] + mu_f[t];
    N_m[t] = U_m[t] + mu_m[t];
    log_Recruits_expected[t] = log(N_f[t]) + log_alpha - beta_scaled * (N_f[t] / 1000.0);
  }

  // 4. Expected returning spawners by sex via log_sum_exp
  for (t in 1:max_age) {
    log_N_exp_f[t] = mu_log_init_f;
    log_N_exp_m[t] = mu_log_init_m;
  }
  for (t in (max_age + 1):T) {
    vector[A] log_ret_f;
    vector[A] log_ret_m;
    for (a in 1:A) {
      int brood_yr = t - ages[a];
      log_ret_f[a] = log(phi_female) + log_Recruits_expected[brood_yr] + log(p_age_f[brood_yr][a]);
      log_ret_m[a] = log1m(phi_female) + log_Recruits_expected[brood_yr] + log(p_age_m[brood_yr][a]);
    }
    log_N_exp_f[t] = log_sum_exp(log_ret_f);
    log_N_exp_m[t] = log_sum_exp(log_ret_m);
  }
}

model {
  // --- Priors (with exponential regularization on scale/rate parameters) ---
  log_alpha ~ normal(2.0, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc_f ~ exponential(4.0);
  sigma_proc_m ~ exponential(4.0);

  phi_female ~ beta(50, 50);

  mu_log_init_f ~ normal(7.5, 2);
  mu_log_init_m ~ normal(7.5, 2);
  sigma_log_init ~ exponential(2.0);

  // Sex-specific Chinook age priors relative to age 5:
  // Females (~10% age-3, ~75% age-4, ~15% age-5) -> log-odds [-0.40, 1.60]
  // Males   (~55% age-3, ~40% age-4, ~5% age-5)  -> log-odds [ 2.40, 2.08]
  mu_age_logit_f ~ normal([-0.40, 1.60]', 0.75);
  sigma_age_f ~ exponential(3.0);
  to_vector(z_age_f) ~ std_normal();

  mu_age_logit_m ~ normal([2.40, 2.08]', 0.75);
  sigma_age_m ~ exponential(3.0);
  to_vector(z_age_m) ~ std_normal();

  // --- Process Model & Jacobians ---
  for (t in 1:T) {
    if (t <= max_age) {
      log(N_f[t]) ~ normal(mu_log_init_f, sigma_log_init);
      log(N_m[t]) ~ normal(mu_log_init_m, sigma_log_init);
    } else {
      log(N_f[t]) ~ normal(log_N_exp_f[t], sigma_proc_f);
      log(N_m[t]) ~ normal(log_N_exp_m[t], sigma_proc_m);
    }

    target += log_mu_f[t] - log(N_f[t]);
    target += log_mu_m[t] - log(N_m[t]);
  }

  // --- Observation Model ---
  for (t in 1:T) {
    if (Rcf[t] >= 0 && Mcf[t] > 0) {
      target += hyper_cont_lpmf(Rcf[t] | N_f[t], Cf[t], Mcf[t]);
    }
    if (Rcm[t] >= 0 && Mcm[t] > 0) {
      target += hyper_cont_lpmf(Rcm[t] | N_m[t], Cm[t], Mcm[t]);
    }

    // Female age composition across all years
    if (sum(age_obs_f[t]) > 0) {
      if (t <= max_age) {
        age_obs_f[t] ~ multinomial(p_age_mean_f);
      } else {
        vector[A] log_qf;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qf[a] = log_Recruits_expected[brood_yr] + log(p_age_f[brood_yr][a]);
        }
        age_obs_f[t] ~ multinomial(softmax(log_qf));
      }
    }

    // Male age composition across all years
    if (sum(age_obs_m[t]) > 0) {
      if (t <= max_age) {
        age_obs_m[t] ~ multinomial(p_age_mean_m);
      } else {
        vector[A] log_qm;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qm[a] = log_Recruits_expected[brood_yr] + log(p_age_m[brood_yr][a]);
        }
        age_obs_m[t] ~ multinomial(softmax(log_qm));
      }
    }
  }
}

generated quantities {
  vector[T] N_total = N_f + N_m;
  vector[T] log_lik;
  array[T] int Rcf_rep;
  array[T] int Rcm_rep;
  array[T, A] int age_rep_f;
  array[T, A] int age_rep_m;

  for (t in 1:T) {
    log_lik[t] = 0;

    if (Rcf[t] >= 0 && Mcf[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(Rcf[t] | N_f[t], Cf[t], Mcf[t]);
      int unmark_f = max({0, Mcf[t] - Cf[t], to_int(round(N_f[t] - Cf[t]))});
      Rcf_rep[t] = safe_hyper_rng(Mcf[t], Cf[t], unmark_f);
    } else {
      Rcf_rep[t] = -9;
    }

    if (Rcm[t] >= 0 && Mcm[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(Rcm[t] | N_m[t], Cm[t], Mcm[t]);
      int unmark_m = max({0, Mcm[t] - Cm[t], to_int(round(N_m[t] - Cm[t]))});
      Rcm_rep[t] = safe_hyper_rng(Mcm[t], Cm[t], unmark_m);
    } else {
      Rcm_rep[t] = -9;
    }

    int n_aged_f = sum(age_obs_f[t]);
    if (n_aged_f > 0) {
      if (t <= max_age) {
        age_rep_f[t] = multinomial_rng(p_age_mean_f, n_aged_f);
      } else {
        vector[A] log_qf;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qf[a] = log_Recruits_expected[brood_yr] + log(p_age_f[brood_yr][a]);
        }
        age_rep_f[t] = multinomial_rng(softmax(log_qf), n_aged_f);
      }
    } else {
      age_rep_f[t] = rep_array(0, A);
    }

    int n_aged_m = sum(age_obs_m[t]);
    if (n_aged_m > 0) {
      if (t <= max_age) {
        age_rep_m[t] = multinomial_rng(p_age_mean_m, n_aged_m);
      } else {
        vector[A] log_qm;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qm[a] = log_Recruits_expected[brood_yr] + log(p_age_m[brood_yr][a]);
        }
        age_rep_m[t] = multinomial_rng(softmax(log_qm), n_aged_m);
      }
    } else {
      age_rep_m[t] = rep_array(0, A);
    }
  }
}


// --- R script ---
// U_f_init <- ifelse(dat$Mcf > 0, dat$Cf - dat$Rcf + dat$Mcf, 0)
// U_m_init <- ifelse(dat$Mcm > 0, dat$Cm - dat$Rcm + dat$Mcm, 0)
// 
// init_2sex_carcass <- function() {
//   list(
//     log_mu_f       = log(pmax(U_f_init, 10)),
//     log_mu_m       = log(pmax(U_m_init, 10)),
//     log_alpha      = 2.0,
//     beta_scaled    = 0.3,
//     sigma_proc_f   = 0.25,
//     sigma_proc_m   = 0.25,
//     phi_female     = 0.5,
//     mu_log_init_f  = log(mean(U_f_init[U_f_init > 0]) * 2),
//     mu_log_init_m  = log(mean(U_m_init[U_m_init > 0]) * 2),
//     sigma_log_init = 0.5,
//     mu_age_logit_f = c(-0.40, 1.60),
//     sigma_age_f    = 0.15,
//     z_age_f        = matrix(0, nrow = nrow(dat), ncol = 2),
//     mu_age_logit_m = c(2.40, 2.08),
//     sigma_age_m    = 0.15,
//     z_age_m        = matrix(0, nrow = nrow(dat), ncol = 2)
//   )
// }

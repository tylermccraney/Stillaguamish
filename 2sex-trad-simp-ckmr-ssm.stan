// 2sex-trad-simp-ckmr-ssm.stan
// Two-Sex Carcass-Only Shared-Age State-Space Stan Model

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

  // Informative Dirichlet prior concentration vectors (length A)
  vector<lower=0>[A] alpha_age_f;
  vector<lower=0>[A] alpha_age_m;
}

transformed data {
  array[T] real U_f;
  array[T] real U_m;
  for (t in 1:T) {
    U_f[t] = (Cf[t] > 0 && Rcf[t] >= 0 && Mcf[t] > 0) ? (Cf[t] - Rcf[t] + Mcf[t]) : 0;
    U_m[t] = (Cm[t] > 0 && Rcm[t] >= 0 && Mcm[t] > 0) ? (Cm[t] - Rcm[t] + Mcm[t]) : 0;
  }
}

parameters {
  // Unconstrained log unobserved spawners (guarantees N > U smoothly)
  vector[T] log_mu_f;
  vector[T] log_mu_m;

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

  // Shared sex-specific age-at-return simplices
  simplex[A] p_age_f;
  simplex[A] p_age_m;
}

transformed parameters {
  vector<lower=0>[T] mu_f = exp(log_mu_f);
  vector<lower=0>[T] mu_m = exp(log_mu_m);

  vector<lower=0>[T] N_f;
  vector<lower=0>[T] N_m;

  vector[T] log_Recruits_expected;
  vector[T] log_N_exp_f;
  vector[T] log_N_exp_m;

  // 1. Spawners and log female-driven Ricker recruitment
  for (t in 1:T) {
    N_f[t] = U_f[t] + mu_f[t];
    N_m[t] = U_m[t] + mu_m[t];
    log_Recruits_expected[t] = log(N_f[t]) + log_alpha - beta_scaled * (N_f[t] / 1000.0);
  }

  // 2. Expected returning spawners by sex via log_sum_exp
  for (t in 1:max_age) {
    log_N_exp_f[t] = mu_log_init_f;
    log_N_exp_m[t] = mu_log_init_m;
  }
  for (t in (max_age + 1):T) {
    vector[A] log_ret_f;
    vector[A] log_ret_m;
    for (a in 1:A) {
      int brood_yr = t - ages[a];
      log_ret_f[a] = log(phi_female) + log_Recruits_expected[brood_yr] + log(p_age_f[a]);
      log_ret_m[a] = log1m(phi_female) + log_Recruits_expected[brood_yr] + log(p_age_m[a]);
    }
    log_N_exp_f[t] = log_sum_exp(log_ret_f);
    log_N_exp_m[t] = log_sum_exp(log_ret_m);
  }
}

model {
  // --- Priors ---
  log_alpha ~ normal(2.0, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc_f ~ exponential(4.0);
  sigma_proc_m ~ exponential(4.0);

  phi_female ~ beta(50, 50);

  mu_log_init_f ~ normal(7.5, 2);
  mu_log_init_m ~ normal(7.5, 2);
  sigma_log_init ~ normal(0.5, 0.25);

  p_age_f ~ dirichlet(alpha_age_f);
  p_age_m ~ dirichlet(alpha_age_m);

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
    if (Cf[t] > 0 && Rcf[t] >= 0 && Mcf[t] > 0) {
      target += hyper_cont_lpmf(Rcf[t] | N_f[t], Cf[t], Mcf[t]);
    }
    if (Cm[t] > 0 && Rcm[t] >= 0 && Mcm[t] > 0) {
      target += hyper_cont_lpmf(Rcm[t] | N_m[t], Cm[t], Mcm[t]);
    }

    // Female age composition across all years
    if (sum(age_obs_f[t]) > 0) {
      if (t <= max_age) {
        age_obs_f[t] ~ multinomial(p_age_f);
      } else {
        vector[A] log_qf;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qf[a] = log_Recruits_expected[brood_yr] + log(p_age_f[a]);
        }
        age_obs_f[t] ~ multinomial(softmax(log_qf));
      }
    }

    // Male age composition across all years
    if (sum(age_obs_m[t]) > 0) {
      if (t <= max_age) {
        age_obs_m[t] ~ multinomial(p_age_m);
      } else {
        vector[A] log_qm;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qm[a] = log_Recruits_expected[brood_yr] + log(p_age_m[a]);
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

    if (Cf[t] > 0 && Rcf[t] >= 0 && Mcf[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(Rcf[t] | N_f[t], Cf[t], Mcf[t]);
      int unmark_f = max({0, Mcf[t] - Cf[t], to_int(round(N_f[t] - Cf[t]))});
      Rcf_rep[t] = safe_hyper_rng(Mcf[t], Cf[t], unmark_f);
    } else {
      Rcf_rep[t] = -9;
    }

    if (Cm[t] > 0 && Rcm[t] >= 0 && Mcm[t] > 0) {
      log_lik[t] += hyper_cont_lpmf(Rcm[t] | N_m[t], Cm[t], Mcm[t]);
      int unmark_m = max({0, Mcm[t] - Cm[t], to_int(round(N_m[t] - Cm[t]))});
      Rcm_rep[t] = safe_hyper_rng(Mcm[t], Cm[t], unmark_m);
    } else {
      Rcm_rep[t] = -9;
    }

    int n_aged_f = sum(age_obs_f[t]);
    if (n_aged_f > 0) {
      if (t <= max_age) {
        age_rep_f[t] = multinomial_rng(p_age_f, n_aged_f);
      } else {
        vector[A] log_qf;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qf[a] = log_Recruits_expected[brood_yr] + log(p_age_f[a]);
        }
        age_rep_f[t] = multinomial_rng(softmax(log_qf), n_aged_f);
      }
    } else {
      age_rep_f[t] = rep_array(0, A);
    }

    int n_aged_m = sum(age_obs_m[t]);
    if (n_aged_m > 0) {
      if (t <= max_age) {
        age_rep_m[t] = multinomial_rng(p_age_m, n_aged_m);
      } else {
        vector[A] log_qm;
        for (a in 1:A) {
          int brood_yr = t - ages[a];
          log_qm[a] = log_Recruits_expected[brood_yr] + log(p_age_m[a]);
        }
        age_rep_m[t] = multinomial_rng(softmax(log_qm), n_aged_m);
      }
    } else {
      age_rep_m[t] = rep_array(0, A);
    }
  }
}


// --- R script ---
// # Example for A = 4 age classes: {2, 3, 4, 5+}
// stan_data$alpha_age_f <- c(0.2, 1.5, 7.5, 0.8)  # Females skewed toward ages 4 & 5+
// stan_data$alpha_age_m <- c(2.5, 5.0, 2.3, 0.2)  # Males skewed toward ages 2 & 3
// 
// U_f_init <- ifelse(dat$Cf > 0 & dat$Mcf > 0, dat$Cf - dat$Rcf + dat$Mcf, 0)
// U_m_init <- ifelse(dat$Cm > 0 & dat$Mcm > 0, dat$Cm - dat$Rcm + dat$Mcm, 0)
// 
// init_2sex_simplex <- function() {
//   list(
//     log_mu_f=log(pmax(U_f_init, 10)),
//     log_mu_m=log(pmax(U_m_init, 10)),
//     log_alpha=2.0,
//     beta_scaled=0.5,
//     sigma_proc_f=0.25,
//     sigma_proc_m=0.25,
//     phi_female=0.5,
//     mu_log_init_f=log(mean(U_f_init[U_f_init > 0]) * 2),
//     mu_log_init_m=log(mean(U_m_init[U_m_init > 0]) * 2),
//     sigma_log_init=0.5,
//     p_age_f=stan_data$alpha_age_f / sum(stan_data$alpha_age_f),
//     p_age_m=stan_data$alpha_age_m / sum(stan_data$alpha_age_m)
//   )
// }

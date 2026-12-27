Close-Kin Mark-Recapture Integrated State Space Model
================
Tyler McCraney, Northwest Indian Fisheries Commission

``` stan
// 1sex-drop-simp-ckmr-issm.stan
// One-Sex Carcass+Migrant Shared-Age Integrated State Space Model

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

transformed data {
  array[T] real U_spawn;
  array[T] real U_mig;

  for (t in 1:T) {
    // Minimum unique spawners known from carcass CKMR
    U_spawn[t] = (C[t] > 0 && Rc[t] >= 0 && Mc[t] > 0) ? (C[t] - Rc[t] + Mc[t]) : 0;

    // Minimum unique run members known from migrating CKMR and/or migrant-carcass MR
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
  vector[T] log_jac_run;
  vector[T] log_Recruits_expected;
  vector[T] log_N_run_expected;

  for (t in 1:T) {
    N_spawn[t] = U_spawn[t] + mu_spawn[t];

    // Uncoupled pre-spawn survival
    s[t] = inv_logit(mu_logit_s + sigma_logit_s * z_logit_s[t]);

    // Smoothly enforce N_run[t] > U_mig[t] with scale = 5.0 & exact Jacobian
    real N_run_raw = N_spawn[t] / s[t];
    if (U_mig[t] > 0) {
      real diff = (N_run_raw - U_mig[t]) / 5.0;
      N_run[t] = U_mig[t] + 5.0 * log1p_exp(diff);
      // d(N_run)/d(N_run_raw) = inv_logit(diff)
      log_jac_run[t] = log_inv_logit(diff) + log(N_run_raw) - log(N_run[t]);
    } else {
      N_run[t] = N_run_raw;
      log_jac_run[t] = 0;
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
  // Priors (with exponential regularization on scale/rate parameters)
  log_alpha ~ normal(1.5, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc ~ exponential(6.5);

  mu_log_init ~ normal(8, 1);
  sigma_log_init ~ exponential(2.0);

  mu_logit_s ~ normal(2.0, 1.0);
  sigma_logit_s ~ exponential(3.5);
  z_logit_s ~ std_normal();

  p_age ~ dirichlet([1.0, 4.0, 4.5, 0.5]');

  // Process model & complete Jacobian for d(log N_run) / d(log_mu_spawn)
  for (t in 1:T) {
    if (t <= max_age) {
      log(N_run[t]) ~ normal(mu_log_init, sigma_log_init);
    } else {
      log(N_run[t]) ~ normal(log_N_run_expected[t], sigma_proc);
    }
    target += log_mu_spawn[t] - log(N_spawn[t]) + log_jac_run[t];
  }

  // Integrated observation model (CKMR + migrant-carcass MR + age)
  for (t in 1:T) {
    // 1. Carcass CKMR (requires smolts + carcasses)
    if (C[t] > 0 && Rc[t] >= 0 && Mc[t] > 0) {
      target += hyper_cont_lpmf(Rc[t] | N_spawn[t], C[t], Mc[t]);
    }

    // 2. Migrating CKMR (requires smolts + migrants)
    if (C[t] > 0 && Rm[t] >= 0 && Mm[t] > 0) {
      target += hyper_cont_lpmf(Rm[t] | N_run[t], C[t], Mm[t]);
    }

    // 3. Within-season migrant-to-carcass MR (works WITH OR WITHOUT smolts)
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
  vector[T] N_morts;          // Total pre-spawn mortalities per year
  array[T] int Rc_rep;
  array[T] int Rm_rep;
  array[T] int Rcm_rep;

  for (t in 1:T) {
    // Direct posterior draw of pre-spawn mortalities
    N_morts[t] = N_run[t] - N_spawn[t];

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
```

#### Simulation 1: Aggregate Parametric Simulation (Internal Consistency Check)

This is a self-consistent generative simulation that draws from the
probability distributions assumed by Stan (i.e., `rnorm`, `rhyper`,
`rmultinom`). It only proves code is working as expected.

``` r
library(cmdstanr)
library(posterior)
library(tidyverse)
library(bayesplot)
library(patchwork)
library(viridisLite)

# 1. Dimensions & true biological parameters
T_years <- 20
ages <- c(2L, 3L, 4L, 5L)
A <- length(ages)
max_age <- max(ages)

# True Ricker & process parameters
log_alpha <- 1.5
beta_scaled <- 0.45
sigma_proc <- 0.15

# Initial run size parameters (years 1..max_age)
mu_log_init <- 8   # ~3,000 returning adults
sigma_log_init <- 0.25

# Hierarchical pre-spawn survival parameters
mu_logit_s <- 2    # plogis(2) ≈ 0.88 survival from migration to spawning
sigma_logit_s <- 0.3

# True age-at-return proportions (matching Dirichlet prior scale)
p_age <- c(0.10, 0.40, 0.45, 0.05)

# 2. Simulate latent population dynamics
N_run_true <- numeric(T_years)
N_spawn_true <- numeric(T_years)
s_true <- numeric(T_years)
log_R_exp <- numeric(T_years)
age_props_cal <- matrix(0, nrow = T_years, ncol = A)

# Years 1 to max_age: initialize N_run
for (t in 1:max_age) {
  N_run_true[t] <- round(exp(rnorm(1, mu_log_init, sigma_log_init)))
  s_true[t] <- plogis(rnorm(1, mu_logit_s, sigma_logit_s))
  N_spawn_true[t] <- round(N_run_true[t] * s_true[t])
  
  # Expected recruits produced by brood year t
  log_R_exp[t] <- log(N_spawn_true[t]) + log_alpha - beta_scaled * (N_spawn_true[t] / 1000.0)
  age_props_cal[t, ] <- p_age
}

# Years (max_age + 1) to T: Ricker cohorts returning across ages
for (t in (max_age + 1):T_years) {
  cohort_returns <- numeric(A)
  for (a in 1:A) {
    brood_yr <- t - ages[a]
    cohort_returns[a] <- exp(log_R_exp[brood_yr]) * p_age[a]
  }
  
  # Calendar year age proportions (matches softmax(log_q_cal) in Stan)
  age_props_cal[t, ] <- cohort_returns / sum(cohort_returns)
  
  # Total returning run with process error
  log_N_run_exp <- log(sum(cohort_returns))
  N_run_true[t] <- round(exp(rnorm(1, log_N_run_exp, sigma_proc)))
  
  # Pre-spawn survival & true spawners
  s_true[t] <- plogis(rnorm(1, mu_logit_s, sigma_logit_s))
  N_spawn_true[t] <- round(N_run_true[t] * s_true[t])
  
  # Expected recruits from brood year t
  log_R_exp[t] <- log(N_spawn_true[t]) + log_alpha - beta_scaled * (N_spawn_true[t] / 1000.0)
}

# 3. Simulate sampling & hypergeometric observations
# Sampling effort per year (adjust to test sparse/missing data)
C_obs <- rep(1000L, T_years) # Unique parents inferred from smolts
Mc_obs <- rep(200L, T_years) # Genotyped carcasses
Mm_obs <- rep(200L, T_years) # Genotyped migrants
n_aged <- (Mc_obs + Mm_obs) * 0.5 # Adults aged per year

Rc_obs <- integer(T_years)
Rm_obs <- integer(T_years)
R_cm_obs <- integer(T_years)
age_obs <- matrix(0L, nrow = T_years, ncol = A)

for (t in 1:T_years) {
  # Ensure sample sizes do not exceed true population sizes in simulation
  C_t <- min(C_obs[t], N_spawn_true[t])
  Mc_t <- min(Mc_obs[t], N_spawn_true[t])
  Mm_t <- min(Mm_obs[t], N_run_true[t])
  
  C_obs[t] <- C_t
  Mc_obs[t] <- Mc_t
  Mm_obs[t] <- Mm_t
  
  # 1. Carcass CKMR: draw Mc_t carcasses from N_spawn_true[t] where C_t are inferred parents
  # rhyper(nn = 1, m = marked, n = unmarked, k = draws)
  Rc_obs[t] <- rhyper(1, m = C_t, n = N_spawn_true[t]-C_t, k = Mc_t)
  
  # 2. Migrating CKMR: draw Mm_t migrants from N_run_true[t] where C_t are inferred parents
  # (assumes pre-spawn mortality is independent of reproductive success)
  Rm_obs[t] <- rhyper(1, m = C_t, n = N_run_true[t]-C_t, k = Mm_t)
  
  # 3. Within-season migrant-to-carcass MR:
  # Among N_run_true[t] migrants, Mm_t were marked. Carcasses (Mc_t) are a random sample of survivors.
  # Under random pre-spawn mortality, marked proportion in carcasses equals Mm_t / N_run_true[t].
  R_cm_obs[t] <- rhyper(1, m = Mm_t, n = N_run_true[t]-Mm_t, k = Mc_t)
  
  # 4. Observed Age Composition
  if (t > max_age && n_aged[t] > 0) {
    age_obs[t, ] <- as.vector(rmultinom(1, size = n_aged[t], prob = age_props_cal[t, ]))
  }
}

# 4. Optional: Inject Missing Years (-9) to test missing-data logic
# Example: Year 15 had no smolt sampling (C = -9), Year 12 had no migrant sampling (Mm = -9), Year 10 had nothing, Year 6 had no carcass sampling (Mc = -9)
C_obs[15] <- -9L; Rc_obs[15] <- -9L; Rm_obs[15] <- -9L

Mm_obs[12] <- -9L; Rm_obs[12] <- -9L; R_cm_obs[12] <- -9L

Mc_obs[10] <- -9L; Mm_obs[10] <- -9L; C_obs[10] <- -9L; Rc_obs[10] <- -9L; Rm_obs[10] <- -9L; R_cm_obs[10] <- -9L

Mc_obs[6] <- -9L; Rc_obs[6] <- -9L; R_cm_obs[6] <- -9L

age_obs[c(6, 10), ] <- 0L

# 5. Package data list ready for stan
(
stan_data <- list(
  T = T_years,
  A = A,
  ages = ages,
  max_age = max_age,
  C = C_obs,
  Mc = Mc_obs,
  Rc = Rc_obs,
  Mm = Mm_obs,
  Rm = Rm_obs,
  R_cm = R_cm_obs,
  age_obs = age_obs
))
```

    ## $T
    ## [1] 20
    ## 
    ## $A
    ## [1] 4
    ## 
    ## $ages
    ## [1] 2 3 4 5
    ## 
    ## $max_age
    ## [1] 5
    ## 
    ## $C
    ##  [1] 1000 1000 1000 1000 1000 1000 1000 1000 1000   -9 1000 1000 1000 1000   -9
    ## [16] 1000 1000 1000 1000 1000
    ## 
    ## $Mc
    ##  [1] 200 200 200 200 200  -9 200 200 200  -9 200 200 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rc
    ##  [1] 79 61 82 69 66 -9 60 58 58 -9 52 90 63 60 -9 81 83 67 74 72
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1] 70 46 77 61 66 52 46 43 37 -9 66 -9 55 55 -9 68 63 67 68 59
    ## 
    ## $R_cm
    ##  [1] 14 11 19  9 11 -9 13  9 10 -9 13 -9 12 11 10 13 11 12 15 11
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]    0    0    0    0
    ##  [7,]   16   83   91   10
    ##  [8,]   22   88   84    6
    ##  [9,]   14   90   86   10
    ## [10,]    0    0    0    0
    ## [11,]   24   81   88    7
    ## [12,]   18   74   93   15
    ## [13,]   20   81   87   12
    ## [14,]   20   79   88   13
    ## [15,]   20   88   85    7
    ## [16,]   11   84  101    4
    ## [17,]   13   94   79   14
    ## [18,]   24   73   92   11
    ## [19,]   28   92   72    8
    ## [20,]   23   91   80    6

``` r
# Keep ground truth for parameter recovery checks
(
truth <- list(
  N_run = N_run_true,
  N_spawn = N_spawn_true,
  s = s_true,
  log_alpha = log_alpha,
  beta_scaled = beta_scaled,
  sigma_proc = sigma_proc,
  p_age = p_age
))
```

    ## $N_run
    ##  [1] 2880 3547 2547 3111 3603 4216 4076 3716 3795 3522 3208 2760 3695 3919 4555
    ## [16] 3340 2935 3257 2949 3337
    ## 
    ## $N_spawn
    ##  [1] 2584 3088 2284 2719 3226 3891 3607 3301 3392 3085 2815 2450 3413 3334 4009
    ## [16] 2924 2509 3042 2446 3038
    ## 
    ## $s
    ##  [1] 0.8970602 0.8705625 0.8966181 0.8740917 0.8954978 0.9229701 0.8849690
    ##  [8] 0.8883573 0.8937327 0.8759420 0.8775593 0.8878244 0.9236709 0.8506321
    ## [15] 0.8800445 0.8754860 0.8547972 0.9339025 0.8294300 0.9104605
    ## 
    ## $log_alpha
    ## [1] 1.5
    ## 
    ## $beta_scaled
    ## [1] 0.45
    ## 
    ## $sigma_proc
    ## [1] 0.15
    ## 
    ## $p_age
    ## [1] 0.10 0.40 0.45 0.05

``` r
#
# 1. Compile & fit the stan model
mod <- cmdstan_model("1sex-drop-simp-ckmr-issm.stan")

fit <- mod$sample(
  data = stan_data,
  parallel_chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.99,
  max_treedepth = 11
)
```

    ## Running MCMC with 4 parallel chains...
    ## 
    ## Chain 1 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 2 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 3 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 4 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 finished in 3.5 seconds.
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 finished in 3.9 seconds.
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 4.1 seconds.
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 finished in 4.2 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 3.9 seconds.
    ## Total execution time: 4.3 seconds.

``` r
# Check sampler diagnostics (divergences, treedepth, E-BFMI)
fit$cmdstan_diagnose()
```

    ## Checking sampler transitions treedepth.
    ## Treedepth satisfactory for all transitions.
    ## 
    ## Checking sampler transitions for divergences.
    ## 2 of 4000 (0.05%) transitions ended with a divergence.
    ## These divergent transitions indicate that HMC is not fully able to explore the posterior distribution.
    ## Try increasing adapt delta closer to 1.
    ## If this doesn't remove all divergences, try to reparameterize the model.
    ## 
    ## Checking E-BFMI - sampler transitions HMC potential energy.
    ## E-BFMI satisfactory.
    ## 
    ## Rank-normalized split effective sample size satisfactory for all parameters.
    ## 
    ## Rank-normalized split R-hat values satisfactory for all parameters.
    ## 
    ## Processing complete.

``` r
# 2. Check scalar & biological parameter recovery
scalar_vars <- c(
  "log_alpha", "beta_scaled", "sigma_proc",
  "mu_logit_s", "sigma_logit_s",
  "mu_log_init", "sigma_log_init",
  "p_age"
)

scalar_summary <- fit$summary(
  variables = scalar_vars,
  mean, median, sd, ~quantile(.x, probs = c(0.025, 0.975)), rhat, ess_bulk
)

# Attach ground truth values for quick comparison
truth_vec <- c(
  truth$log_alpha, truth$beta_scaled, truth$sigma_proc,
  mu_logit_s, sigma_logit_s,
  mu_log_init, sigma_log_init,
  truth$p_age
)
(
  scalar_recovery <- 
    scalar_summary %>%
    mutate(
      true_value = truth_vec,
      covered_95 = true_value >= `2.5%` & true_value <= `97.5%`) %>%
    select(variable, true_value, median, `2.5%`, `97.5%`, covered_95, rhat, ess_bulk)
)
```

    ## # A tibble: 11 × 8
    ##    variable       true_value median  `2.5%` `97.5%` covered_95  rhat ess_bulk
    ##    <chr>               <dbl>  <dbl>   <dbl>   <dbl> <lgl>      <dbl>    <dbl>
    ##  1 log_alpha            1.5  1.66   1.29     2.05   TRUE       1.00     1689.
    ##  2 beta_scaled          0.45 0.492  0.375    0.624  TRUE       1.00     1662.
    ##  3 sigma_proc           0.15 0.136  0.0696   0.232  TRUE       1.00     1834.
    ##  4 mu_logit_s           2    2.02   1.54     2.80   TRUE       1.000    3071.
    ##  5 sigma_logit_s        0.3  0.182  0.00870  0.760  TRUE       1.00     1593.
    ##  6 mu_log_init          8    8.06   7.87     8.27   TRUE       1.00     3474.
    ##  7 sigma_log_init       0.25 0.161  0.0637   0.486  TRUE       1.00     2574.
    ##  8 p_age[1]             0.1  0.0966 0.0857   0.108  TRUE       1.000    5532.
    ##  9 p_age[2]             0.4  0.422  0.402    0.441  FALSE      1.000    6598.
    ## 10 p_age[3]             0.45 0.433  0.414    0.453  TRUE       1.00     7341.
    ## 11 p_age[4]             0.05 0.0475 0.0399   0.0563 TRUE       1.00     8169.

``` r
# 3. Extract time-series posteriors (N_run & N_spawn)
extract_ts_post <- function(fit_obj, param_name, truth_vals) {
  fit_obj$summary(
    variables = param_name,
    median,
    ~quantile(.x, probs = c(0.025, 0.975))) %>%
    mutate(
      year = as.integer(gsub(".*\\[(\\d+)\\]", "\\1", variable)),
      parameter = param_name,
      true_value = truth_vals) %>%
    rename(
      q025 = `2.5%`,
      q975 = `97.5%`)}

df_run <- extract_ts_post(fit, "N_run", truth$N_run)
df_spawn <- extract_ts_post(fit, "N_spawn", truth$N_spawn)

# Annotate years with missing data (-9) to see how the integrated SSM bridges gaps
missing_notes <- 
  tibble(
    year = 1:stan_data$T,
    data_status = case_when(
      stan_data$C == -9 & stan_data$Mm == -9 ~ "No Data",
      stan_data$C == -9 ~ "No Smolts",
      stan_data$Mm == -9 ~ "No Migrants",
      stan_data$Mc == -9 ~ "No Carcasses",
      TRUE ~ "Complete Data"))

plot_df <- 
  bind_rows(df_run, df_spawn) %>%
  left_join(missing_notes, by = "year") %>%
  mutate(
    parameter = recode(
      parameter,
      "N_run" = "Migrating Run Abundance (N_run)",
      "N_spawn" = "Spawning Abundance (N_spawn)"),
    covered_95 = true_value >= q025 & true_value <= q975)

cat(sprintf(
  "\n95%% Credible Interval Coverage: %.1f%% (%d / %d state estimates)\n",
  mean(plot_df$covered_95) * 100,
  sum(plot_df$covered_95),
  nrow(plot_df)
))
```

    ## 
    ## 95% Credible Interval Coverage: 92.5% (37 / 40 state estimates)

``` r
# 4. Plot posterior intervals vs. ground truth
plot_post_vs_true <- function(plot_df) {
  ggplot(plot_df, aes(x = year)) +
  geom_ribbon(aes(ymin = q025, ymax = q975), fill = "#FDE725FF") +
  geom_line(aes(y = median), color = "white", linewidth = 0.9) +
  geom_line(aes(y = true_value), color = "#440154FF", linewidth = 0.7) +
  geom_point(aes(y = true_value, shape = data_status), color = "#440154FF", size = 2.8, stroke = 1, fill = "white") +
  facet_wrap(~ parameter, ncol = 1) +
  scale_shape_manual(
    values = c(
      "Complete Data" = 21,
      "No Smolts" = 22,
      "No Carcasses" = 24,
      "No Migrants" = 25,
      "No Data" = 23)) +
  scale_x_continuous(n.breaks = 20) +
  labs(
    title = "CKMR State-Space Model: Parameter Recovery",
    subtitle = "White line & yellow ribbons: posterior median and 95% CIs; Purple = True simulated abundance",
    # x = Calendar~Year~'('*italic(t)*')',
    x = "Calendar Year (t)",
    y = "Escapement (N)",
    shape = "Observations:") +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    panel.grid.major.x = element_blank(),
    panel.grid.minor.x = element_blank(),
    strip.text = element_text(face = "bold"))
}

plot_post_vs_true(plot_df)
```

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-1-1.png)<!-- -->

``` r
color_scheme_set("viridis")

# Helper function to run PPCs for a single recapture stream
run_ppc_stream <- function(y_obs, rep_var_name, stream_title, fit_obj) {
  # 1. Filter out missing years (-9)
  valid_idx <- which(y_obs >= 0)
  y_valid <- y_obs[valid_idx]
  
  # 2. Extract draws matrix [iterations x years] and subset to valid years
  yrep_mat <- fit_obj$draws(rep_var_name, format = "draws_matrix")[, valid_idx, drop = FALSE]
  
  # 3. Year-by-year posterior predictive intervals (50% & 90% CIs vs. observed counts)
  p_intervals <- ppc_intervals(
    y = y_valid,
    yrep = yrep_mat,
    x = valid_idx,
    prob = 0.50,
    prob_outer = 0.90) +
    labs(
      title = paste0(stream_title, ": Year-by-Year Fit"),
      subtitle = "Points = Observed | Thick/thin bars = 50% & 90% predictive intervals",
      x = "Calendar Year (t)",
      y = "Recapture / Match Count") +
    scale_x_continuous(breaks = valid_idx) +
    theme_minimal(base_size = 11) +
    theme(panel.grid.minor = element_blank(), legend.position = "bottom")
  
  # 4. Total recaptures test statistic (checks overall bias & overdispersion)
  p_stat <- ppc_stat(
    y = y_valid,
    yrep = yrep_mat,
    stat = "sum") +
    labs(
      title = "Total Matches",
      subtitle = "T(y) = sum across valid years",
      x = "Cumulative Matches") +
    theme_minimal(base_size = 11) +
    theme(legend.position = "bottom")
  
  # Combine side-by-side
  p_intervals + p_stat + plot_layout(widths = c(2.2, 1))
}

# Generate PPC panels for all three streams
ppc_rc <- run_ppc_stream(stan_data$Rc, "Rc_rep", "Carcass CKMR (Rc)", fit)
ppc_rm <- run_ppc_stream(stan_data$Rm, "Rm_rep", "Migrating CKMR (Rm)", fit)
ppc_rcm <- run_ppc_stream(stan_data$R_cm, "Rcm_rep", "Migrant-to-Carcass MR (R_cm)", fit)

# Stack all three rows into a single diagnostic figure
(ppc_rc / ppc_rm / ppc_rcm) +
  # plot_layout(guides = "collect", axes = "collect", axis_titles = "collect") +
  plot_annotation(
    title = "CKMR-SSM Posterior Predictive Checks (Observed vs. Replicated Matches)",
    theme = theme(plot.title = element_text(face = "bold", size = 14)))
```

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

#### Simulation 2: Individual-Based Model / Pedigree Simulation (Misspecification Stress-Test)

This is a mechanistic, agent-based operating model that simulates
individual adult life histories, sex ratios, Dirichlet-multinomial
reproductive skew (`alpha_fec`), sex-biased pre-spawn survival
(`fem_surv_offset`), and capture across sampling events. It is designed
to violate some assumptions of our model (e.g., no sex) so we can get
some sense if estimates are robust in real-world settings.

``` r
#
# 1. Dimensions & true biological parameters
# T_years <- 20
# ages <- c(2L, 3L, 4L, 5L)
# A <- length(ages)
# max_age <- max(ages)

# Ricker & process parameters
# log_alpha <- 1.5
# beta_scaled <- 0.45
# sigma_proc <- 0.15

# Initial run size & pre-spawn survival
# mu_log_init <- 8
# sigma_log_init <- 0.25
# mu_logit_s <- 2
# sigma_logit_s <- 0.3
# p_age <- c(0.10, 0.40, 0.45, 0.05)

# 2. Individual-level realism & sampling controls
n_smolts_sampled <- 1000L # Smolts genotyped per year (i.e., drives endogenous C_t)
Mm_target <- 200L # Target migrants sampled per year
Mc_target <- 200L # Target carcasses sampled per year
n_aged_target <- 200L # Target adults aged per year

# Reproductive skew (Dirichlet concentration parameter alpha_fec):
# alpha_fec = 100 -> Near-equal fecundity (matches standard hypergeometric assumption)
# alpha_fec = 1.0 -> Exponential family sizes (moderate salmonid sweepstakes)
# alpha_fec = 0.3 -> Heavy reproductive skew (stress-tests C_t shrinkage & bias)
alpha_fec <- 1.5

# Pre-spawn survival selectivity (0 = random mortality; >0 = females survive better)
fem_surv_offset <- 0.0

# 3. Initialize Storage
N_run_true <- integer(T_years)
N_spawn_true <- integer(T_years)
s_true <- numeric(T_years)
log_R_exp <- numeric(T_years)

C_obs <- integer(T_years)
Mc_obs <- integer(T_years)
Rc_obs <- integer(T_years)
Mm_obs <- integer(T_years)
Rm_obs <- integer(T_years)
R_cm_obs <- integer(T_years)
age_obs <- matrix(0L, nrow = T_years, ncol = A)

# Store full individual tables if you want to inspect pedigrees later
adult_pedigree <- vector("list", T_years)
smolt_pedigree <- vector("list", T_years)

# 4. Simulate year-by-year individual dynamics & sampling
for (t in 1:T_years) {
  
  # A. Determine true run size & individual ages
  if (t <= max_age) {
    N_run_t <- as.integer(round(exp(rnorm(1, mu_log_init, sigma_log_init))))
    ind_ages <- sample(ages, size = N_run_t, replace = TRUE, prob = p_age)
  } else {
    # Expected recruits returning at each age from past brood years
    cohort_returns <- numeric(A)
    for (a in 1:A) {
      brood_yr <- t - ages[a]
      cohort_returns[a] <- exp(log_R_exp[brood_yr]) * p_age[a]
    }
    age_props_t <- cohort_returns / sum(cohort_returns)
    
    log_N_run_exp <- log(sum(cohort_returns))
    N_run_t <- as.integer(round(exp(rnorm(1, log_N_run_exp, sigma_proc))))
    ind_ages <- sample(ages, size = N_run_t, replace = TRUE, prob = age_props_t)
  }
  N_run_true[t] <- N_run_t
  
  # B. Create individual adult population table
  # Assign unique fish IDs, sex (50/50), and individual pre-spawn survival
  base_logit_s <- rnorm(1, mu_logit_s, sigma_logit_s)
  sex_vec <- sample(c("F", "M"), size = N_run_t, replace = TRUE)
  ind_logit_s <- base_logit_s + ifelse(sex_vec == "F", fem_surv_offset / 2, -fem_surv_offset / 2)
  
  adults <- data.frame(
    fish_id = paste0("Y", t, "_A", seq_len(N_run_t)),
    sex = sex_vec,
    age = ind_ages,
    survived = rbinom(N_run_t, size = 1, prob = plogis(ind_logit_s)) == 1
  )
  
  # Ensure at least 1 male and 1 female survive to spawn
  if (sum(adults$survived & adults$sex == "F") == 0) adults$survived[which(adults$sex == "F")[1]] <- TRUE
  if (sum(adults$survived & adults$sex == "M") == 0) adults$survived[which(adults$sex == "M")[1]] <- TRUE
  
  N_spawn_true[t] <- sum(adults$survived)
  s_true[t] <- N_spawn_true[t] / N_run_true[t]
  
  # Expected Ricker recruits for future years
  log_R_exp[t] <- log(N_spawn_true[t]) + log_alpha - beta_scaled * (N_spawn_true[t] / 1000.0)
  
  # C. Simulate sampling events on actual individuals
  # 1. Migrant sampling (before pre-spawn mortality)
  Mm_t <- min(Mm_target, N_run_t)
  adults$sampled_mig <- FALSE
  adults$sampled_mig[sample(seq_len(N_run_t), size = Mm_t, replace = FALSE)] <- TRUE
  
  # 2. Carcass sampling (only among fish that survived to spawn)
  spawner_idx <- which(adults$survived)
  Mc_t <- min(Mc_target, length(spawner_idx))
  adults$sampled_carc <- FALSE
  adults$sampled_carc[sample(spawner_idx, size = Mc_t, replace = FALSE)] <- TRUE
  
  # 3. Age composition sampling (sampled from migrating run for t > max_age)
  if (t > max_age && n_aged_target > 0) {
    aged_idx <- sample(seq_len(N_run_t), size = min(n_aged_target, N_run_t), replace = FALSE)
    age_obs[t, ] <- as.integer(table(factor(adults$age[aged_idx], levels = ages)))
  }
  
  # D. Simulate reproduction & smolt pedigree (endogenous C_t)
  fem_spawners <- adults[adults$survived & adults$sex == "F", ]
  male_spawners <- adults[adults$survived & adults$sex == "M", ]
  
  # Draw relative individual reproductive weights via Gamma (= Dirichlet weights)
  w_fem <- rgamma(nrow(fem_spawners),  shape = alpha_fec, rate = 1)
  w_male <- rgamma(nrow(male_spawners), shape = alpha_fec, rate = 1)
  
  # Assign each sampled smolt a mother and a father from the spawning pool
  smolts <- data.frame(
    smolt_id = paste0("Y", t, "_S", seq_len(n_smolts_sampled)),
    mother_id = sample(fem_spawners$fish_id,  size = n_smolts_sampled, replace = TRUE, prob = w_fem),
    father_id = sample(male_spawners$fish_id, size = n_smolts_sampled, replace = TRUE, prob = w_male)
  )
  
  # Inferred unique parents from smolt genotypes (both mothers and fathers)
  inferred_parents <- unique(c(smolts$mother_id, smolts$father_id))
  adults$inferred_parent <- adults$fish_id %in% inferred_parents
  
  # E. Tally observed counts directly from individual overlaps
  C_obs[t] <- length(inferred_parents)
  Mm_obs[t] <- sum(adults$sampled_mig)
  Mc_obs[t] <- sum(adults$sampled_carc)
  Rc_obs[t] <- sum(adults$sampled_carc & adults$inferred_parent)
  Rm_obs[t] <- sum(adults$sampled_mig  & adults$inferred_parent)
  R_cm_obs[t] <- sum(adults$sampled_mig  & adults$sampled_carc)
  
  adult_pedigree[[t]] <- adults
  smolt_pedigree[[t]] <- smolts
}

# 5. Inject missing years (-9) to match previous setup
C_obs[15] <- -9L; Rc_obs[15] <- -9L; Rm_obs[15] <- -9L

Mm_obs[12] <- -9L; Rm_obs[12] <- -9L; R_cm_obs[12] <- -9L

Mc_obs[10] <- -9L; Mm_obs[10] <- -9L; C_obs[10] <- -9L; Rc_obs[10] <- -9L; Rm_obs[10] <- -9L; R_cm_obs[10] <- -9L

Mc_obs[6] <- -9L; Rc_obs[6] <- -9L; R_cm_obs[6] <- -9L

age_obs[c(6, 10), ] <- 0L

# 6. Package data for cmdstanr
(
stan_data <- list(
  T = T_years,
  A = A,
  ages = ages,
  max_age = max_age,
  C = C_obs,
  Mc = Mc_obs,
  Rc = Rc_obs,
  Mm = Mm_obs,
  Rm = Rm_obs,
  R_cm = R_cm_obs,
  age_obs = age_obs
))
```

    ## $T
    ## [1] 20
    ## 
    ## $A
    ## [1] 4
    ## 
    ## $ages
    ## [1] 2 3 4 5
    ## 
    ## $max_age
    ## [1] 5
    ## 
    ## $C
    ##  [1] 1177 1262 1010 1070 1185 1331 1390 1272 1254   -9 1449 1328 1287 1282   -9
    ## [16] 1361 1262 1316 1111 1253
    ## 
    ## $Mc
    ##  [1] 200 200 200 200 200  -9 200 200 200  -9 200 200 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rc
    ##  [1] 107  94 119 119 101  -9  70  98  92  -9  64  85  73  89  -9  77  76  78 110
    ## [20]  92
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1]  82  80 112  97  83  62  63  77  69  -9  64  -9  79  70  -9  58  66  85  77
    ## [20]  75
    ## 
    ## $R_cm
    ##  [1] 15 10 24 22 15 -9  9 13  9 -9  6 -9 11 10  9  7  6 11 20  9
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]    0    0    0    0
    ##  [7,]   20   79   94    7
    ##  [8,]   17   76   99    8
    ##  [9,]   19   72   99   10
    ## [10,]    0    0    0    0
    ## [11,]   24   87   81    8
    ## [12,]   19   79   95    7
    ## [13,]   19   85   85   11
    ## [14,]   22   52  107   19
    ## [15,]   28   76   85   11
    ## [16,]   30   79   80   11
    ## [17,]   24   83   82   11
    ## [18,]   21   90   73   16
    ## [19,]   18   70  103    9
    ## [20,]   21   84   83   12

``` r
(
truth <- list(
  N_run = N_run_true,
  N_spawn = N_spawn_true,
  s = s_true,
  log_alpha = log_alpha,
  beta_scaled = beta_scaled,
  sigma_proc = sigma_proc,
  p_age = p_age
))
```

    ## $N_run
    ##  [1] 2912 3271 2071 2279 2847 3913 4592 3262 3235 3003 4519 3843 3725 3460 3458
    ## [16] 4622 3572 3414 2671 3211
    ## 
    ## $N_spawn
    ##  [1] 2397 2867 1743 1955 2510 3297 3997 2863 2948 2692 4175 3383 3147 3033 3069
    ## [16] 3828 3026 3158 2212 2880
    ## 
    ## $s
    ##  [1] 0.8231456 0.8764904 0.8416224 0.8578324 0.8816298 0.8425760 0.8704268
    ##  [8] 0.8776824 0.9112828 0.8964369 0.9238770 0.8803018 0.8448322 0.8765896
    ## [15] 0.8875072 0.8282129 0.8471445 0.9250146 0.8281542 0.8969168
    ## 
    ## $log_alpha
    ## [1] 1.5
    ## 
    ## $beta_scaled
    ## [1] 0.45
    ## 
    ## $sigma_proc
    ## [1] 0.15
    ## 
    ## $p_age
    ## [1] 0.10 0.40 0.45 0.05

``` r
# Inspect how C_t fluctuates
data.frame(
  year = 1:T_years,
  N_run = N_run_true,
  N_spawn = N_spawn_true,
  C_obs = C_obs,
  Rc_obs = Rc_obs,
  Rm_obs = Rm_obs,
  R_cm = R_cm_obs
)
```

    ##    year N_run N_spawn C_obs Rc_obs Rm_obs R_cm
    ## 1     1  2912    2397  1177    107     82   15
    ## 2     2  3271    2867  1262     94     80   10
    ## 3     3  2071    1743  1010    119    112   24
    ## 4     4  2279    1955  1070    119     97   22
    ## 5     5  2847    2510  1185    101     83   15
    ## 6     6  3913    3297  1331     -9     62   -9
    ## 7     7  4592    3997  1390     70     63    9
    ## 8     8  3262    2863  1272     98     77   13
    ## 9     9  3235    2948  1254     92     69    9
    ## 10   10  3003    2692    -9     -9     -9   -9
    ## 11   11  4519    4175  1449     64     64    6
    ## 12   12  3843    3383  1328     85     -9   -9
    ## 13   13  3725    3147  1287     73     79   11
    ## 14   14  3460    3033  1282     89     70   10
    ## 15   15  3458    3069    -9     -9     -9    9
    ## 16   16  4622    3828  1361     77     58    7
    ## 17   17  3572    3026  1262     76     66    6
    ## 18   18  3414    3158  1316     78     85   11
    ## 19   19  2671    2212  1111    110     77   20
    ## 20   20  3211    2880  1253     92     75    9

``` r
fit <- mod$sample(
  data = stan_data,
  parallel_chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.99,
  max_treedepth = 11
)
```

    ## Running MCMC with 4 parallel chains...
    ## 
    ## Chain 1 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 2 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 3 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 4 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 1 finished in 2.5 seconds.
    ## Chain 3 finished in 2.5 seconds.
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 2.6 seconds.
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 finished in 2.9 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 2.6 seconds.
    ## Total execution time: 3.0 seconds.

``` r
# Check sampler diagnostics (divergences, treedepth, E-BFMI)
fit$cmdstan_diagnose()
```

    ## Checking sampler transitions treedepth.
    ## Treedepth satisfactory for all transitions.
    ## 
    ## Checking sampler transitions for divergences.
    ## No divergent transitions found.
    ## 
    ## Checking E-BFMI - sampler transitions HMC potential energy.
    ## E-BFMI satisfactory.
    ## 
    ## Rank-normalized split effective sample size satisfactory for all parameters.
    ## 
    ## Rank-normalized split R-hat values satisfactory for all parameters.
    ## 
    ## Processing complete, no problems detected.

``` r
# 2. Check scalar & biological parameter recovery
scalar_summary <- fit$summary(
  variables = scalar_vars,
  mean, median, sd, ~quantile(.x, probs = c(0.025, 0.975)), rhat, ess_bulk
)

# Attach ground truth values for quick comparison
(
truth_vec <- c(
  truth$log_alpha, truth$beta_scaled, truth$sigma_proc,
  mu_logit_s, sigma_logit_s,
  mu_log_init, sigma_log_init,
  truth$p_age
))
```

    ##  [1] 1.50 0.45 0.15 2.00 0.30 8.00 0.25 0.10 0.40 0.45 0.05

``` r
(
scalar_recovery <- 
    scalar_summary %>%
    mutate(
      true_value = truth_vec,
      covered_95 = true_value >= `2.5%` & true_value <= `97.5%`) %>%
    select(variable, true_value, median, `2.5%`, `97.5%`, covered_95, rhat, ess_bulk)
)
```

    ## # A tibble: 11 × 8
    ##    variable       true_value median  `2.5%` `97.5%` covered_95  rhat ess_bulk
    ##    <chr>               <dbl>  <dbl>   <dbl>   <dbl> <lgl>      <dbl>    <dbl>
    ##  1 log_alpha            1.5  1.77   1.51     2.05   FALSE       1.00    2558.
    ##  2 beta_scaled          0.45 0.517  0.430    0.612  TRUE        1.00    2490.
    ##  3 sigma_proc           0.15 0.163  0.107    0.257  TRUE        1.00    3269.
    ##  4 mu_logit_s           2    1.75   1.41     2.20   TRUE        1.00    2863.
    ##  5 sigma_logit_s        0.3  0.179  0.00685  0.657  TRUE        1.00    1045.
    ##  6 mu_log_init          8    7.83   7.56     8.11   TRUE        1.00    2937.
    ##  7 sigma_log_init       0.25 0.246  0.126    0.634  TRUE        1.00    3101.
    ##  8 p_age[1]             0.1  0.111  0.0991   0.124  TRUE        1.00    4708.
    ##  9 p_age[2]             0.4  0.391  0.371    0.410  TRUE        1.00    8480.
    ## 10 p_age[3]             0.45 0.445  0.425    0.464  TRUE        1.00    6826.
    ## 11 p_age[4]             0.05 0.0531 0.0450   0.0621 TRUE        1.00    8000.

``` r
# 3. Extract time-series posteriors (N_run & N_spawn)
df_run <- extract_ts_post(fit, "N_run", truth$N_run)

df_spawn <- extract_ts_post(fit, "N_spawn", truth$N_spawn)

plot_df <- 
  bind_rows(df_run, df_spawn) %>%
  left_join(missing_notes, by = "year") %>%
  mutate(
    parameter = recode(
      parameter,
      "N_run" = "Migrating Run Abundance (N_run)",
      "N_spawn" = "Spawning Abundance (N_spawn)"),
    covered_95 = true_value >= q025 & true_value <= q975)

cat(sprintf(
  "\n95%% Credible Interval Coverage: %.1f%% (%d / %d state estimates)\n",
  mean(plot_df$covered_95) * 100,
  sum(plot_df$covered_95),
  nrow(plot_df)
))
```

    ## 
    ## 95% Credible Interval Coverage: 100.0% (40 / 40 state estimates)

``` r
# 4. Plot posterior intervals vs. ground truth
plot_post_vs_true(plot_df)
```

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-3-1.png)<!-- -->

``` r
# Generate PPC panels for all three streams
ppc_rc <- run_ppc_stream(stan_data$Rc, "Rc_rep", "Carcass CKMR (Rc)", fit)

ppc_rm <- run_ppc_stream(stan_data$Rm, "Rm_rep", "Migrating CKMR (Rm)", fit)

ppc_rcm <- run_ppc_stream(stan_data$R_cm, "Rcm_rep", "Migrant-to-Carcass MR (R_cm)", fit)

# Stack all three rows into a single diagnostic figure
(ppc_rc / ppc_rm / ppc_rcm) +
  # plot_layout(guides = "collect", axes = "collect", axis_titles = "collect") +
  plot_annotation(
    title = "CKMR-SSM Posterior Predictive Checks (Observed vs. Replicated Matches)",
    theme = theme(plot.title = element_text(face = "bold", size = 14))
  )
```

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-4-1.png)<!-- -->

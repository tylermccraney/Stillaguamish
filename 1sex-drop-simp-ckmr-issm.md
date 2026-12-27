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
# Example: Year 15 had no smolt sampling (C = -9), Year 12 had no migrant sampling (Mm = -9), Year 10 had nothing, Year 9 had no carcass sampling (Mc = -9)
C_obs[15] <- -9L; Rc_obs[15] <- -9L; Rm_obs[15] <- -9L

Mm_obs[12] <- -9L; Rm_obs[12] <- -9L; R_cm_obs[12] <- -9L

Mc_obs[10] <- -9L; Mm_obs[10] <- -9L; C_obs[10] <- -9L; Rc_obs[10] <- -9L; Rm_obs[10] <- -9L; R_cm_obs[10] <- -9L

Mc_obs[9] <- -9L; Rc_obs[9] <- -9L; R_cm_obs[9] <- -9L

age_obs[c(9, 10), ] <- 0L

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
    ##  [1] 200 200 200 200 200 200 200 200  -9  -9 200 200 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rc
    ##  [1] 73 77 40 68 74 76 94 54 -9 -9 93 70 65 76 -9 65 41 68 69 85
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1] 50 73 40 73 59 68 93 44 72 -9 89 -9 64 67 -9 68 42 53 65 90
    ## 
    ## $R_cm
    ##  [1] 12 11  5 12 12 15 11  9 -9 -9 16 -9 13 15 11 10 12 12  9 15
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]   13   64  113   10
    ##  [7,]   30   80   75   15
    ##  [8,]   26   80   84   10
    ##  [9,]    0    0    0    0
    ## [10,]    0    0    0    0
    ## [11,]   21   78   84   17
    ## [12,]   24   95   73    8
    ## [13,]   17   86   87   10
    ## [14,]   27   76   86   11
    ## [15,]   25   70   94   11
    ## [16,]   18   75   98    9
    ## [17,]   22   80   89    9
    ## [18,]   11   80   95   14
    ## [19,]   21   67  104    8
    ## [20,]   18   69   98   15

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
    ##  [1] 3225 2611 5545 3190 2861 3235 2477 4162 3043 3251 2360 3323 3419 3014 2838
    ## [16] 3216 4623 3686 3344 2506
    ## 
    ## $N_spawn
    ##  [1] 2963 2338 4583 2824 2683 2803 2255 3628 2709 2754 2171 2998 3070 2532 2604
    ## [16] 2854 4011 3094 2983 2162
    ## 
    ## $s
    ##  [1] 0.9188010 0.8952669 0.8265642 0.8853344 0.9378324 0.8664393 0.9103380
    ##  [8] 0.8717148 0.8900763 0.8470783 0.9197716 0.9020580 0.8978191 0.8401679
    ## [15] 0.9176684 0.8875363 0.8676259 0.8394728 0.8919627 0.8628193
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
data.frame(
  year = 1:T_years,
  C = C_obs,
  Mc = Mc_obs,
  Mm = Mm_obs,
  Rc = Rc_obs,
  Rm = Rm_obs,
  R_cm = R_cm_obs,
  N_run = N_run_true,
  s = round(s_true, 2),
  N_spawn = N_spawn_true
)
```

    ##    year    C  Mc  Mm Rc Rm R_cm N_run    s N_spawn
    ## 1     1 1000 200 200 73 50   12  3225 0.92    2963
    ## 2     2 1000 200 200 77 73   11  2611 0.90    2338
    ## 3     3 1000 200 200 40 40    5  5545 0.83    4583
    ## 4     4 1000 200 200 68 73   12  3190 0.89    2824
    ## 5     5 1000 200 200 74 59   12  2861 0.94    2683
    ## 6     6 1000 200 200 76 68   15  3235 0.87    2803
    ## 7     7 1000 200 200 94 93   11  2477 0.91    2255
    ## 8     8 1000 200 200 54 44    9  4162 0.87    3628
    ## 9     9 1000  -9 200 -9 72   -9  3043 0.89    2709
    ## 10   10   -9  -9  -9 -9 -9   -9  3251 0.85    2754
    ## 11   11 1000 200 200 93 89   16  2360 0.92    2171
    ## 12   12 1000 200  -9 70 -9   -9  3323 0.90    2998
    ## 13   13 1000 200 200 65 64   13  3419 0.90    3070
    ## 14   14 1000 200 200 76 67   15  3014 0.84    2532
    ## 15   15   -9 200 200 -9 -9   11  2838 0.92    2604
    ## 16   16 1000 200 200 65 68   10  3216 0.89    2854
    ## 17   17 1000 200 200 41 42   12  4623 0.87    4011
    ## 18   18 1000 200 200 68 53   12  3686 0.84    3094
    ## 19   19 1000 200 200 69 65    9  3344 0.89    2983
    ## 20   20 1000 200 200 85 90   15  2506 0.86    2162

``` r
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

    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 1 finished in 2.3 seconds.
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 finished in 2.3 seconds.
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 finished in 2.5 seconds.
    ## Chain 4 finished in 2.5 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 2.4 seconds.
    ## Total execution time: 2.6 seconds.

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
scalar_vars <- c(
  "log_alpha", "beta_scaled", "sigma_proc",
  "mu_logit_s", "sigma_logit_s",
  "mu_log_init", "sigma_log_init",
  "p_age"
)

(
scalar_summary <- fit$summary(
  variables = scalar_vars,
  mean, median, sd, ~quantile(.x, probs = c(0.025, 0.975)), rhat, ess_bulk
))
```

    ## # A tibble: 11 × 8
    ##    variable         mean median      sd  `2.5%` `97.5%`  rhat ess_bulk
    ##    <chr>           <dbl>  <dbl>   <dbl>   <dbl>   <dbl> <dbl>    <dbl>
    ##  1 log_alpha      1.29   1.28   0.138   1.02     1.57   1.00     2631.
    ##  2 beta_scaled    0.419  0.416  0.0462  0.336    0.515  1.00     2453.
    ##  3 sigma_proc     0.186  0.181  0.0422  0.120    0.284  1.00     3805.
    ##  4 mu_logit_s     2.62   2.56   0.441   1.94     3.68   1.00     2891.
    ##  5 sigma_logit_s  0.214  0.153  0.204   0.00610  0.743  1.00     2765.
    ##  6 mu_log_init    8.14   8.14   0.158   7.83     8.46   1.00     2455.
    ##  7 sigma_log_init 0.311  0.273  0.152   0.138    0.706  1.00     2746.
    ##  8 p_age[1]       0.103  0.103  0.00593 0.0920   0.115  1.00     5322.
    ##  9 p_age[2]       0.389  0.389  0.0100  0.370    0.408  1.000    8182.
    ## 10 p_age[3]       0.452  0.452  0.00993 0.433    0.472  1.00     7011.
    ## 11 p_age[4]       0.0560 0.0558 0.00447 0.0478   0.0651 1.00     7999.

``` r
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
    ##  1 log_alpha            1.5  1.28   1.02     1.57   TRUE       1.00     2631.
    ##  2 beta_scaled          0.45 0.416  0.336    0.515  TRUE       1.00     2453.
    ##  3 sigma_proc           0.15 0.181  0.120    0.284  TRUE       1.00     3805.
    ##  4 mu_logit_s           2    2.56   1.94     3.68   TRUE       1.00     2891.
    ##  5 sigma_logit_s        0.3  0.153  0.00610  0.743  TRUE       1.00     2765.
    ##  6 mu_log_init          8    8.14   7.83     8.46   TRUE       1.00     2455.
    ##  7 sigma_log_init       0.25 0.273  0.138    0.706  TRUE       1.00     2746.
    ##  8 p_age[1]             0.1  0.103  0.0920   0.115  TRUE       1.00     5322.
    ##  9 p_age[2]             0.4  0.389  0.370    0.408  TRUE       1.000    8182.
    ## 10 p_age[3]             0.45 0.452  0.433    0.472  TRUE       1.00     7011.
    ## 11 p_age[4]             0.05 0.0558 0.0478   0.0651 TRUE       1.00     7999.

``` r
# 3. Extract time-series posteriors (e.g., N_run; N_spawn)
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

df_mort <- extract_ts_post(fit, "N_morts", truth$N_run-truth$N_spawn)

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
  bind_rows(df_run, df_mort, df_spawn) %>%
  left_join(y = missing_notes, by = "year") %>%
  mutate(
    parameter = factor(
      parameter, 
      levels = c("N_run", "N_morts", "N_spawn"),
      labels = c("Total Run (N_run)", "Pre-Spawn Mortality (N_morts)", "Escapement (N_spawn)"), 
      ordered = TRUE
    ),
    covered_95 = true_value >= q025 & true_value <= q975)

cat(sprintf(
  "\n95%% Credible Interval Coverage: %.1f%% (%d / %d state estimates)\n",
  mean(plot_df$covered_95) * 100,
  sum(plot_df$covered_95),
  nrow(plot_df)
))
```

    ## 
    ## 95% Credible Interval Coverage: 88.3% (53 / 60 state estimates)

``` r
# 4. Plot posterior intervals vs. ground truth
plot_post_vs_true <- function(plot_df) {
  ggplot(plot_df, aes(x = year)) +
    geom_ribbon(aes(ymin = q025, ymax = q975), fill = "#FDE725FF") +
    geom_line(aes(y = median), color = "white", linewidth = 0.9) +
    geom_line(aes(y = true_value), color = "#440154FF", linewidth = 0.7) +
    geom_point(aes(y = true_value, shape = data_status), color = "#440154FF", size = 2.8, stroke = 1, fill = "white") +
    facet_wrap(vars(parameter), ncol = 1, scales = "free_y") +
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
      x = "Calendar Year (t)",
      y = "Count",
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
ppc_rc / ppc_rm / ppc_rcm +
  plot_layout(guides = "collect", axes = "collect", axis_titles = "collect") +
  plot_annotation(
    title = "CKMR-SSM Posterior Predictive Checks (Observed vs. Replicated Matches)",
    theme = theme(plot.title = element_text(face = "bold", size = 14), legend.position = "bottom"))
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
# 1. Dimensions & true biological parameters
list(T_years = T_years, ages = ages, A = A, max_age = max_age)
```

    ## $T_years
    ## [1] 20
    ## 
    ## $ages
    ## [1] 2 3 4 5
    ## 
    ## $A
    ## [1] 4
    ## 
    ## $max_age
    ## [1] 5

``` r
# Ricker & process parameters
c(log_alpha = log_alpha, beta_scaled = beta_scaled, sigma_proc = sigma_proc)
```

    ##   log_alpha beta_scaled  sigma_proc 
    ##        1.50        0.45        0.15

``` r
# Initial run size & pre-spawn survival
list(mu_log_init = mu_log_init, sigma_log_init = sigma_log_init, mu_logit_s = mu_logit_s, sigma_logit_s = sigma_logit_s, p_age = p_age)
```

    ## $mu_log_init
    ## [1] 8
    ## 
    ## $sigma_log_init
    ## [1] 0.25
    ## 
    ## $mu_logit_s
    ## [1] 2
    ## 
    ## $sigma_logit_s
    ## [1] 0.3
    ## 
    ## $p_age
    ## [1] 0.10 0.40 0.45 0.05

``` r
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

Mc_obs[9] <- -9L; Rc_obs[9] <- -9L; R_cm_obs[9] <- -9L

age_obs[c(9, 10), ] <- 0L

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
    ##  [1] 1414 1114 1122 1062 1113 1390 1295 1428 1267   -9 1282 1332 1445 1388   -9
    ## [16] 1322 1336 1301 1138 1231
    ## 
    ## $Mc
    ##  [1] 200 200 200 200 200 200 200 200  -9  -9 200 200 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rc
    ##  [1]  71 101  99 111 112  75  91  67  -9  -9  81  85  53  66  -9  81  74  80  81
    ## [20]  82
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1]  65  93 112  94  91  69  67  64  71  -9  77  -9  62  66  -9  79  74  78  86
    ## [20]  78
    ## 
    ## $R_cm
    ##  [1]  6 15 25 18 22  8  6  7 -9 -9 18 -9  8  9 16 14  5  9 14 16
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]   17   73   97   13
    ##  [7,]   27   81   84    8
    ##  [8,]   19   77   95    9
    ##  [9,]    0    0    0    0
    ## [10,]    0    0    0    0
    ## [11,]   20   75   95   10
    ## [12,]   27   95   75    3
    ## [13,]   24   86   78   12
    ## [14,]   22   78   90   10
    ## [15,]   15   78   90   17
    ## [16,]   22   60  106   12
    ## [17,]   32   80   77   11
    ## [18,]   14   88   90    8
    ## [19,]   17   75  100    8
    ## [20,]   14   82   99    5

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
    ##  [1] 4744 2420 2387 2383 2481 4354 3627 4710 3480 2659 3393 3548 4895 4207 3288
    ## [16] 3794 3772 3462 2742 3094
    ## 
    ## $N_spawn
    ##  [1] 4101 2101 2132 2031 2125 3670 3247 4021 2926 2349 3066 3120 4523 3962 2860
    ## [16] 3409 3344 3218 2491 2692
    ## 
    ## $s
    ##  [1] 0.8644604 0.8681818 0.8931713 0.8522870 0.8565095 0.8429031 0.8952302
    ##  [8] 0.8537155 0.8408046 0.8834148 0.9036251 0.8793687 0.9240041 0.9417637
    ## [15] 0.8698297 0.8985240 0.8865323 0.9295205 0.9084610 0.8700711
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
  C = C_obs,
  Mc = Mc_obs,
  Mm = Mm_obs,
  Rc = Rc_obs,
  Rm = Rm_obs,
  R_cm = R_cm_obs,
  N_run = N_run_true,
  s = round(s_true, 2),
  N_spawn = N_spawn_true
)
```

    ##    year    C  Mc  Mm  Rc  Rm R_cm N_run    s N_spawn
    ## 1     1 1414 200 200  71  65    6  4744 0.86    4101
    ## 2     2 1114 200 200 101  93   15  2420 0.87    2101
    ## 3     3 1122 200 200  99 112   25  2387 0.89    2132
    ## 4     4 1062 200 200 111  94   18  2383 0.85    2031
    ## 5     5 1113 200 200 112  91   22  2481 0.86    2125
    ## 6     6 1390 200 200  75  69    8  4354 0.84    3670
    ## 7     7 1295 200 200  91  67    6  3627 0.90    3247
    ## 8     8 1428 200 200  67  64    7  4710 0.85    4021
    ## 9     9 1267  -9 200  -9  71   -9  3480 0.84    2926
    ## 10   10   -9  -9  -9  -9  -9   -9  2659 0.88    2349
    ## 11   11 1282 200 200  81  77   18  3393 0.90    3066
    ## 12   12 1332 200  -9  85  -9   -9  3548 0.88    3120
    ## 13   13 1445 200 200  53  62    8  4895 0.92    4523
    ## 14   14 1388 200 200  66  66    9  4207 0.94    3962
    ## 15   15   -9 200 200  -9  -9   16  3288 0.87    2860
    ## 16   16 1322 200 200  81  79   14  3794 0.90    3409
    ## 17   17 1336 200 200  74  74    5  3772 0.89    3344
    ## 18   18 1301 200 200  80  78    9  3462 0.93    3218
    ## 19   19 1138 200 200  81  86   14  2742 0.91    2491
    ## 20   20 1231 200 200  82  78   16  3094 0.87    2692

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
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 finished in 2.4 seconds.
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 2.7 seconds.
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 finished in 3.0 seconds.
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 finished in 3.3 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 2.9 seconds.
    ## Total execution time: 3.3 seconds.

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
    ##  1 log_alpha            1.5  1.56   1.28     1.83   TRUE       1.00     2314.
    ##  2 beta_scaled          0.45 0.441  0.359    0.529  TRUE       1.00     2097.
    ##  3 sigma_proc           0.15 0.161  0.102    0.265  TRUE       1.00     2690.
    ##  4 mu_logit_s           2    2.84   2.17     3.93   FALSE      1.00     2938.
    ##  5 sigma_logit_s        0.3  0.200  0.00804  0.956  TRUE       1.00     1915.
    ##  6 mu_log_init          8    7.84   7.50     8.22   TRUE       1.00     3588.
    ##  7 sigma_log_init       0.25 0.324  0.171    0.797  TRUE       1.000    3946.
    ##  8 p_age[1]             0.1  0.103  0.0918   0.116  TRUE       1.00     4536.
    ##  9 p_age[2]             0.4  0.396  0.377    0.414  TRUE       1.000    9557.
    ## 10 p_age[3]             0.45 0.452  0.433    0.471  TRUE       1.000    8241.
    ## 11 p_age[4]             0.05 0.0492 0.0410   0.0577 TRUE       1.00     7096.

``` r
# 3. Extract time-series posteriors (N_run & N_spawn)
df_run <- extract_ts_post(fit, "N_run", truth$N_run)

df_mort <- extract_ts_post(fit, "N_morts", truth$N_run-truth$N_spawn)

df_spawn <- extract_ts_post(fit, "N_spawn", truth$N_spawn)

plot_df <- 
  bind_rows(df_run, df_mort, df_spawn) %>%
  left_join(y = missing_notes, by = "year") %>%
  mutate(
    parameter = factor(
      parameter, 
      levels = c("N_run", "N_morts", "N_spawn"),
      labels = c("Total Run (N_run)", "Pre-Spawn Mortality (N_morts)", "Escapement (N_spawn)"), 
      ordered = TRUE
    ),
    covered_95 = true_value >= q025 & true_value <= q975)

cat(sprintf(
  "\n95%% Credible Interval Coverage: %.1f%% (%d / %d state estimates)\n",
  mean(plot_df$covered_95) * 100,
  sum(plot_df$covered_95),
  nrow(plot_df)
))
```

    ## 
    ## 95% Credible Interval Coverage: 83.3% (50 / 60 state estimates)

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
ppc_rc / ppc_rm / ppc_rcm +
  plot_layout(guides = "collect", axes = "collect", axis_titles = "collect") +
  plot_annotation(
    title = "CKMR-SSM Posterior Predictive Checks (Observed vs. Replicated Matches)",
    theme = theme(plot.title = element_text(face = "bold", size = 14), legend.position = "bottom"))
```

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-4-1.png)<!-- -->

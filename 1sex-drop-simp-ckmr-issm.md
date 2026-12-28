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
```

    ## This is cmdstanr version 0.9.0

    ## - CmdStanR documentation and vignettes: mc-stan.org/cmdstanr

    ## - CmdStan path: /Users/tylermccraney/.cmdstan/cmdstan-2.40.0

    ## - CmdStan version: 2.40.0

``` r
library(posterior)
```

    ## This is posterior version 1.7.0

    ## 
    ## Attaching package: 'posterior'

    ## The following objects are masked from 'package:stats':
    ## 
    ##     mad, sd, var

    ## The following objects are masked from 'package:base':
    ## 
    ##     %in%, match

``` r
library(tidyverse)
```

    ## ── Attaching core tidyverse packages ──────────────────────── tidyverse 2.0.0 ──
    ## ✔ dplyr     1.2.1     ✔ readr     2.2.0
    ## ✔ forcats   1.0.1     ✔ stringr   1.6.0
    ## ✔ ggplot2   4.0.3     ✔ tibble    3.3.1
    ## ✔ lubridate 1.9.5     ✔ tidyr     1.3.2
    ## ✔ purrr     1.2.2

    ## ── Conflicts ────────────────────────────────────────── tidyverse_conflicts() ──
    ## ✖ dplyr::filter() masks stats::filter()
    ## ✖ dplyr::lag()    masks stats::lag()
    ## ℹ Use the conflicted package (<http://conflicted.r-lib.org/>) to force all conflicts to become errors

``` r
library(bayesplot)
```

    ## This is bayesplot version 1.16.0
    ## - Online documentation and vignettes at mc-stan.org/bayesplot
    ## - bayesplot theme set to bayesplot::theme_default()
    ##    * Does _not_ affect other ggplot2 plots
    ##    * See ?bayesplot_theme_set for details on theme setting
    ## 
    ## Attaching package: 'bayesplot'
    ## 
    ## The following object is masked from 'package:posterior':
    ## 
    ##     rhat

``` r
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
    ##  [1]  85  92  88 116  86  67  55  55  -9  -9 103  45  53  62  -9  72  76  68  84
    ## [20]  52
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1] 65 70 69 95 71 49 53 46 65 -9 84 -9 58 51 -9 59 68 56 78 54
    ## 
    ## $R_cm
    ##  [1] 18 14 14 17 13  8  7  8 -9 -9 16 -9  6 10 15 16 13 14 17  8
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]   25   81   88    6
    ##  [7,]   18   84   89    9
    ##  [8,]    8   85  100    7
    ##  [9,]    0    0    0    0
    ## [10,]    0    0    0    0
    ## [11,]   25   77   85   13
    ## [12,]   18   86   89    7
    ## [13,]   31   69   88   12
    ## [14,]   16   85   87   12
    ## [15,]   21   84   83   12
    ## [16,]   16   84   92    8
    ## [17,]   17   81   99    3
    ## [18,]   22   80   94    4
    ## [19,]   17   93   78   12
    ## [20,]   18   85   89    8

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
    ##  [1] 2762 2694 2807 2094 2683 3878 3971 4092 3810 3114 2396 3752 3657 3879 4239
    ## [16] 3300 3263 3179 2566 3631
    ## 
    ## $N_spawn
    ##  [1] 2444 2320 2509 1854 2459 3243 3416 3489 3447 2420 2102 3416 3300 3460 3858
    ## [16] 2940 2801 2850 2262 3123
    ## 
    ## $s
    ##  [1] 0.8849758 0.8610088 0.8937409 0.8854167 0.9163844 0.8361577 0.8603254
    ##  [8] 0.8526422 0.9046878 0.7772238 0.8771563 0.9105184 0.9022609 0.8919989
    ## [15] 0.9100827 0.8909352 0.8583499 0.8965435 0.8814070 0.8601555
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

    ##    year    C  Mc  Mm  Rc Rm R_cm N_run    s N_spawn
    ## 1     1 1000 200 200  85 65   18  2762 0.88    2444
    ## 2     2 1000 200 200  92 70   14  2694 0.86    2320
    ## 3     3 1000 200 200  88 69   14  2807 0.89    2509
    ## 4     4 1000 200 200 116 95   17  2094 0.89    1854
    ## 5     5 1000 200 200  86 71   13  2683 0.92    2459
    ## 6     6 1000 200 200  67 49    8  3878 0.84    3243
    ## 7     7 1000 200 200  55 53    7  3971 0.86    3416
    ## 8     8 1000 200 200  55 46    8  4092 0.85    3489
    ## 9     9 1000  -9 200  -9 65   -9  3810 0.90    3447
    ## 10   10   -9  -9  -9  -9 -9   -9  3114 0.78    2420
    ## 11   11 1000 200 200 103 84   16  2396 0.88    2102
    ## 12   12 1000 200  -9  45 -9   -9  3752 0.91    3416
    ## 13   13 1000 200 200  53 58    6  3657 0.90    3300
    ## 14   14 1000 200 200  62 51   10  3879 0.89    3460
    ## 15   15   -9 200 200  -9 -9   15  4239 0.91    3858
    ## 16   16 1000 200 200  72 59   16  3300 0.89    2940
    ## 17   17 1000 200 200  76 68   13  3263 0.86    2801
    ## 18   18 1000 200 200  68 56   14  3179 0.90    2850
    ## 19   19 1000 200 200  84 78   17  2566 0.88    2262
    ## 20   20 1000 200 200  52 54    8  3631 0.86    3123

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

    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1

    ## Chain 2 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2

    ## Chain 3 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3

    ## Chain 4 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4

    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 finished in 3.0 seconds.
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 finished in 3.2 seconds.
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 1 finished in 3.6 seconds.
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 3.8 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 3.4 seconds.
    ## Total execution time: 4.0 seconds.

    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.

``` r
# Check sampler diagnostics (divergences, treedepth, E-BFMI)
fit$cmdstan_diagnose()
```

    ## Checking sampler transitions treedepth.
    ## Treedepth satisfactory for all transitions.
    ## 
    ## Checking sampler transitions for divergences.
    ## 1 of 4000 (0.03%) transitions ended with a divergence.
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

(
scalar_summary <- fit$summary(
  variables = scalar_vars,
  mean, median, sd, ~quantile(.x, probs = c(0.025, 0.975)), rhat, ess_bulk
))
```

    ## # A tibble: 11 × 8
    ##    variable         mean median      sd  `2.5%` `97.5%`  rhat ess_bulk
    ##    <chr>           <dbl>  <dbl>   <dbl>   <dbl>   <dbl> <dbl>    <dbl>
    ##  1 log_alpha      1.66   1.66   0.190   1.28     2.02   1.00     1486.
    ##  2 beta_scaled    0.501  0.500  0.0662  0.374    0.631  1.00     1383.
    ##  3 sigma_proc     0.154  0.148  0.0452  0.0825   0.258  0.999    1399.
    ##  4 mu_logit_s     1.83   1.80   0.236   1.43     2.37   1.00     2310.
    ##  5 sigma_logit_s  0.167  0.128  0.145   0.00414  0.534  1.00     1551.
    ##  6 mu_log_init    7.87   7.87   0.0876  7.69     8.04   1.00     3040.
    ##  7 sigma_log_init 0.167  0.147  0.0881  0.0631   0.405  1.00     2489.
    ##  8 p_age[1]       0.0962 0.0962 0.00580 0.0852   0.108  1.00     3582.
    ##  9 p_age[2]       0.410  0.410  0.00990 0.391    0.430  1.00     8401.
    ## 10 p_age[3]       0.449  0.450  0.00979 0.431    0.469  1.00     5353.
    ## 11 p_age[4]       0.0439 0.0438 0.00405 0.0364   0.0521 1.00     5152.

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
    ##  1 log_alpha            1.5  1.66   1.28     2.02   TRUE       1.00     1486.
    ##  2 beta_scaled          0.45 0.500  0.374    0.631  TRUE       1.00     1383.
    ##  3 sigma_proc           0.15 0.148  0.0825   0.258  TRUE       0.999    1399.
    ##  4 mu_logit_s           2    1.80   1.43     2.37   TRUE       1.00     2310.
    ##  5 sigma_logit_s        0.3  0.128  0.00414  0.534  TRUE       1.00     1551.
    ##  6 mu_log_init          8    7.87   7.69     8.04   TRUE       1.00     3040.
    ##  7 sigma_log_init       0.25 0.147  0.0631   0.405  TRUE       1.00     2489.
    ##  8 p_age[1]             0.1  0.0962 0.0852   0.108  TRUE       1.00     3582.
    ##  9 p_age[2]             0.4  0.410  0.391    0.430  TRUE       1.00     8401.
    ## 10 p_age[3]             0.45 0.450  0.431    0.469  TRUE       1.00     5353.
    ## 11 p_age[4]             0.05 0.0438 0.0364   0.0521 TRUE       1.00     5152.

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
    ## 95% Credible Interval Coverage: 96.7% (58 / 60 state estimates)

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

    ## `stat_bin()` using `bins = 30`. Pick better value `binwidth`.
    ## `stat_bin()` using `bins = 30`. Pick better value `binwidth`.
    ## `stat_bin()` using `bins = 30`. Pick better value `binwidth`.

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
    ##  [1] 1260 1274 1245 1124 1306 1373 1280 1333 1263   -9 1152 1316 1291 1311   -9
    ## [16] 1380 1289 1216 1311 1161
    ## 
    ## $Mc
    ##  [1] 200 200 200 200 200 200 200 200  -9  -9 200 200 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rc
    ##  [1]  90  89  96 105  81  59  86  83  -9  -9 104  81  85  90  -9  76  89  94  78
    ## [20] 109
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1] 83 63 70 91 74 61 75 73 64 -9 75 -9 83 75 -9 61 75 72 69 86
    ## 
    ## $R_cm
    ##  [1] 10  7  8 15  6  9  8 11 -9 -9 12 -9 13  8 11  8  8 14 13 14
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]   22   87   77   14
    ##  [7,]   14   83   95    8
    ##  [8,]   18   79   93   10
    ##  [9,]    0    0    0    0
    ## [10,]    0    0    0    0
    ## [11,]   21   75   91   13
    ## [12,]   21   97   71   11
    ## [13,]   22   78   93    7
    ## [14,]   18   79   94    9
    ## [15,]   21   66  100   13
    ## [16,]   21   85   86    8
    ## [17,]   18   86   92    4
    ## [18,]   17   85   89    9
    ## [19,]   28   69   90   13
    ## [20,]   33   80   70   17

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
    ##  [1] 3526 3835 3549 2525 3598 4067 3290 3794 3284 3249 2755 3677 3474 3452 2765
    ## [16] 4460 3483 3216 3647 2704
    ## 
    ## $N_spawn
    ##  [1] 2981 3143 2894 2199 3136 3778 2976 3442 2939 2973 2356 3313 3130 3087 2541
    ## [16] 3952 3041 2627 3257 2321
    ## 
    ## $s
    ##  [1] 0.8454339 0.8195567 0.8154410 0.8708911 0.8715953 0.9289403 0.9045593
    ##  [8] 0.9072219 0.8949452 0.9150508 0.8551724 0.9010063 0.9009787 0.8942642
    ## [15] 0.9189873 0.8860987 0.8730979 0.8168532 0.8930628 0.8583580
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

    ##    year    C  Mc  Mm  Rc Rm R_cm N_run    s N_spawn
    ## 1     1 1260 200 200  90 83   10  3526 0.85    2981
    ## 2     2 1274 200 200  89 63    7  3835 0.82    3143
    ## 3     3 1245 200 200  96 70    8  3549 0.82    2894
    ## 4     4 1124 200 200 105 91   15  2525 0.87    2199
    ## 5     5 1306 200 200  81 74    6  3598 0.87    3136
    ## 6     6 1373 200 200  59 61    9  4067 0.93    3778
    ## 7     7 1280 200 200  86 75    8  3290 0.90    2976
    ## 8     8 1333 200 200  83 73   11  3794 0.91    3442
    ## 9     9 1263  -9 200  -9 64   -9  3284 0.89    2939
    ## 10   10   -9  -9  -9  -9 -9   -9  3249 0.92    2973
    ## 11   11 1152 200 200 104 75   12  2755 0.86    2356
    ## 12   12 1316 200  -9  81 -9   -9  3677 0.90    3313
    ## 13   13 1291 200 200  85 83   13  3474 0.90    3130
    ## 14   14 1311 200 200  90 75    8  3452 0.89    3087
    ## 15   15   -9 200 200  -9 -9   11  2765 0.92    2541
    ## 16   16 1380 200 200  76 61    8  4460 0.89    3952
    ## 17   17 1289 200 200  89 75    8  3483 0.87    3041
    ## 18   18 1216 200 200  94 72   14  3216 0.82    2627
    ## 19   19 1311 200 200  78 69   13  3647 0.89    3257
    ## 20   20 1161 200 200 109 86   14  2704 0.86    2321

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

    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:

    ## Chain 1 Exception: normal_lpdf: Scale parameter is 0, but must be positive! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 148, column 6 to column 58)

    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,

    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.

    ## Chain 1

    ## Chain 2 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:

    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)

    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,

    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.

    ## Chain 2

    ## Chain 3 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:

    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)

    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,

    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.

    ## Chain 3

    ## Chain 4 Iteration:    1 / 2000 [  0%]  (Warmup)

    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:

    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)

    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,

    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.

    ## Chain 4

    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 1 finished in 3.7 seconds.
    ## Chain 2 finished in 3.7 seconds.
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 finished in 4.5 seconds.
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 4.7 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 4.1 seconds.
    ## Total execution time: 4.8 seconds.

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
    ##  1 log_alpha            1.5  1.81   1.47     2.20   TRUE       1.00     2497.
    ##  2 beta_scaled          0.45 0.541  0.431    0.672  TRUE       1.00     2438.
    ##  3 sigma_proc           0.15 0.147  0.0918   0.236  TRUE       1.00     2992.
    ##  4 mu_logit_s           2    1.60   1.29     2.02   TRUE       1.00     2681.
    ##  5 sigma_logit_s        0.3  0.155  0.00655  0.621  TRUE       1.00     1236.
    ##  6 mu_log_init          8    8.10   7.89     8.36   TRUE       1.00     2878.
    ##  7 sigma_log_init       0.25 0.185  0.0857   0.520  TRUE       1.00     2503.
    ##  8 p_age[1]             0.1  0.106  0.0943   0.119  TRUE       1.00     3866.
    ##  9 p_age[2]             0.4  0.403  0.384    0.422  TRUE       1.00    10178.
    ## 10 p_age[3]             0.45 0.439  0.419    0.458  TRUE       1.000    6399.
    ## 11 p_age[4]             0.05 0.0525 0.0442   0.0617 TRUE       1.00     7315.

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
    ## 95% Credible Interval Coverage: 91.7% (55 / 60 state estimates)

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

    ## `stat_bin()` using `bins = 30`. Pick better value `binwidth`.
    ## `stat_bin()` using `bins = 30`. Pick better value `binwidth`.
    ## `stat_bin()` using `bins = 30`. Pick better value `binwidth`.

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-4-1.png)<!-- -->

``` r
library(furrr)
```

    ## Loading required package: future

``` r
plan(multisession, workers = parallel::detectCores() - 2)

# 1. Define the 8-scenario design grid
design_grid <- tribble(
  ~scenario, ~label,                      ~alpha_fec, ~fem_surv_offset, ~miss_mode,
  "S1",      "Ideal / Model-Matched",     100.0,      0.0,              "none",
  "S2",      "Baseline (Realistic)",      1.5,        0.0,              "moderate",
  "S3",      "Moderate Skew",             0.8,        0.0,              "moderate",
  "S4",      "Severe Sweepstakes Skew",   0.3,        0.0,              "moderate",
  "S5",      "Female Survival Advantage", 1.5,        0.8,              "moderate",
  "S6",      "Male Survival Advantage",   1.5,       -0.8,              "moderate",
  "S7",      "Data-Sparse Monitoring",    1.5,        0.0,              "sparse",
  "S8",      "Worst-Case Compound",       0.3,        0.8,              "sparse"
) %>%
  crossing(rep_id = 1:50) %>%
  mutate(seed = 10000 + row_number())

# 2. Compile Stan model
# mod <- cmdstan_model("1sex-drop-simp-ckmr-issm.stan")

# 3. Single-replicate runner returning tidy scalar + state summaries
run_one_rep <- function(scenario, label, alpha_fec, fem_surv_offset, miss_mode, rep_id, seed) {
  set.seed(seed)

  # -> Call IBM generator function here:
  sim <- simulate_ibm_ckmr(
    alpha_fec = alpha_fec,
    fem_surv_offset = fem_surv_offset,
    miss_mode = miss_mode
  )

  fit <- mod$sample(
    data = sim$stan_data,
    init = make_init_fn(sim$stan_data),
    chains = 4,
    parallel_chains = 1,
    iter_warmup = 1000,
    iter_sampling = 1000,
    adapt_delta = 0.99,
    max_treedepth = 11,
    refresh = 0,
    show_messages = FALSE
  )

  diag <- fit$diagnostic_summary(quiet = TRUE)

  # Extract summaries & join ground truth
  fit$summary(
    variables = c("log_alpha", "beta_scaled", "sigma_proc", "mu_logit_s", "p_age", "N_run", "N_spawn"),
    median, ~quantile(.x, probs = c(0.025, 0.975)), rhat, ess_bulk
  ) %>%
    left_join(sim$truth_tbl, by = "variable") %>%
    mutate(
      scenario = scenario,
      label = label,
      rep_id = rep_id,
      n_divergent = sum(diag$num_divergent),
      max_rhat = max(rhat, na.rm = TRUE),
      min_ess = min(ess_bulk, na.rm = TRUE)
    )
}

# Wrapper Function to Simulate an Individual-Based Model (IBM) for CKMR
#
# @param n_init Integer. Initial population size.
# @param n_years Integer. Total years to simulate (including burn-in).
# @param burn_in Integer. Years to discard before sampling begins.
# @param survival_rates Numeric vector. Annual survival probabilities (e.g., c(juvenile, adult)).
# @param fecundity Numeric. Mean offspring per reproductive adult per year.
# @param sample_size Integer. Number of individuals sampled per year post burn-in.
# @param lethal_sampling Logical. Whether sampled individuals are removed from the population.
# @param seed Integer (optional). Random seed for reproducibility.
#
# @return A list containing:
#   - `samples`: Data frame of sampled individuals (ID, birth year, sample year, sex, age).
#   - `pedigree`: Full pedigree table (ID, mother_ID, father_ID, birth_year).
#   - `kin_pairs`: Identified Parent-Offspring Pairs (POPs) and Half-Sibling Pairs (HSPs).
#   - `pop_trajectory`: Annual total and adult abundance across the simulation.
simulate_ibm_ckmr <- function(
    alpha_fec = 1.5,
    fem_surv_offset = 0.0,
    miss_mode = c("none", "moderate", "sparse"),
    T_years = 20L,
    ages = c(2L, 3L, 4L, 5L),
    log_alpha = 1.5,
    beta_scaled = 0.45,
    sigma_proc = 0.15,
    mu_log_init = 8,
    sigma_log_init = 0.25,
    mu_logit_s = 2,
    sigma_logit_s = 0.3,
    p_age = c(0.10, 0.40, 0.45, 0.05),
    n_smolts_sampled = 1000L,
    Mm_target = 200L,
    Mc_target = 200L,
    n_aged_target = 200L
) {
  miss_mode <- match.arg(miss_mode)
  A <- length(ages)
  max_age <- max(ages)
  
  # 1. Initialize storage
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
  
  # 2. Simulate year-by-year individual dynamics & sampling
  for (t in 1:T_years) {
    # A. Determine true run size & individual ages
    if (t <= max_age) {
      N_run_t <- as.integer(round(exp(rnorm(1, mu_log_init, sigma_log_init))))
      ind_ages <- sample(ages, size = N_run_t, replace = TRUE, prob = p_age)
    } else {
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
    
    # B. Individual adult population & sex-specific pre-spawn survival
    base_logit_s <- rnorm(1, mu_logit_s, sigma_logit_s)
    sex_vec <- sample(c("F", "M"), size = N_run_t, replace = TRUE)
    ind_logit_s <- base_logit_s + ifelse(sex_vec == "F", fem_surv_offset / 2, -fem_surv_offset / 2)
    
    survived <- rbinom(N_run_t, size = 1, prob = plogis(ind_logit_s)) == 1
    if (sum(survived & sex_vec == "F") == 0) survived[which(sex_vec == "F")[1]] <- TRUE
    if (sum(survived & sex_vec == "M") == 0) survived[which(sex_vec == "M")[1]] <- TRUE
    
    N_spawn_true[t] <- sum(survived)
    s_true[t] <- N_spawn_true[t] / N_run_true[t]
    log_R_exp[t] <- log(N_spawn_true[t]) + log_alpha - beta_scaled * (N_spawn_true[t] / 1000.0)
    
    # C. Simulate sampling events
    Mm_t <- min(Mm_target, N_run_t)
    sampled_mig <- rep(FALSE, N_run_t)
    sampled_mig[sample(seq_len(N_run_t), size = Mm_t, replace = FALSE)] <- TRUE
    
    spawner_idx <- which(survived)
    Mc_t <- min(Mc_target, length(spawner_idx))
    sampled_carc <- rep(FALSE, N_run_t)
    sampled_carc[sample(spawner_idx, size = Mc_t, replace = FALSE)] <- TRUE
    
    if (t > max_age && n_aged_target > 0) {
      aged_idx <- sample(seq_len(N_run_t), size = min(n_aged_target, N_run_t), replace = FALSE)
      age_obs[t, ] <- as.integer(table(factor(ind_ages[aged_idx], levels = ages)))
    }
    
    # D. Reproduction & smolt pedigree (Dirichlet-multinomial reproductive skew)
    fem_idx <- which(survived & sex_vec == "F")
    male_idx <- which(survived & sex_vec == "M")
    
    w_fem <- rgamma(length(fem_idx), shape = alpha_fec, rate = 1)
    w_male <- rgamma(length(male_idx), shape = alpha_fec, rate = 1)
    
    mothers <- sample(fem_idx, size = n_smolts_sampled, replace = TRUE, prob = w_fem)
    fathers <- sample(male_idx, size = n_smolts_sampled, replace = TRUE, prob = w_male)
    
    inferred_parents <- unique(c(mothers, fathers))
    inferred_flag <- seq_len(N_run_t) %in% inferred_parents
    
    # E. Tally observed counts
    C_obs[t] <- length(inferred_parents)
    Mm_obs[t] <- sum(sampled_mig)
    Mc_obs[t] <- sum(sampled_carc)
    Rc_obs[t] <- sum(sampled_carc & inferred_flag)
    Rm_obs[t] <- sum(sampled_mig & inferred_flag)
    R_cm_obs[t] <- sum(sampled_mig & sampled_carc)
  }
  
  # 3. Apply missing-data scenarios (-9)
  if (miss_mode %in% c("moderate", "sparse")) {
    # Moderate missingness (matches Simulation 2 setup)
    C_obs[15] <- -9L; Rc_obs[15] <- -9L; Rm_obs[15] <- -9L
    Mm_obs[12] <- -9L; Rm_obs[12] <- -9L; R_cm_obs[12] <- -9L
    Mc_obs[10] <- -9L; Mm_obs[10] <- -9L; C_obs[10] <- -9L
    Rc_obs[10] <- -9L; Rm_obs[10] <- -9L; R_cm_obs[10] <- -9L
    Mc_obs[9]  <- -9L; Rc_obs[9]  <- -9L; R_cm_obs[9]  <- -9L
    age_obs[c(9, 10), ] <- 0L
  }
  
  if (miss_mode == "sparse") {
    # Additional sparse-monitoring gaps (e.g., intermittent smolt & migrant years)
    no_smolt_yrs <- c(6, 11, 18)
    C_obs[no_smolt_yrs] <- -9L; Rc_obs[no_smolt_yrs] <- -9L; Rm_obs[no_smolt_yrs] <- -9L
    
    no_mig_yrs <- c(7, 14, 17)
    Mm_obs[no_mig_yrs] <- -9L; Rm_obs[no_mig_yrs] <- -9L; R_cm_obs[no_mig_yrs] <- -9L
    
    no_carc_yrs <- c(8, 16)
    Mc_obs[no_carc_yrs] <- -9L; Rc_obs[no_carc_yrs] <- -9L; R_cm_obs[no_carc_yrs] <- -9L
    age_obs[c(8, 16), ] <- 0L
  }
  
  # 4. Package Stan data & ground-truth table matching fit$summary() variable names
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
  )
  
  truth_tbl <- tibble::tibble(
    variable = c(
      "log_alpha", "beta_scaled", "sigma_proc", "mu_logit_s",
      paste0("p_age[", seq_len(A), "]"),
      paste0("N_run[", seq_len(T_years), "]"),
      paste0("N_spawn[", seq_len(T_years), "]")
    ),
    param_group = c(
      "log_alpha", "beta_scaled", "sigma_proc", "mu_logit_s",
      rep("p_age", A),
      rep("N_run", T_years),
      rep("N_spawn", T_years)
    ),
    true_value = c(
      log_alpha, beta_scaled, sigma_proc, mu_logit_s,
      p_age,
      N_run_true,
      N_spawn_true
    )
  )
  
  list(stan_data = stan_data, truth_tbl = truth_tbl)
}


make_init_fn <- function(stan_data) {
  T_yrs <- stan_data$T
  A <- stan_data$A
  
  # Compute exact lower bounds matching Stan's transformed data block
  U_spawn <- numeric(T_yrs)
  U_mig <- numeric(T_yrs)
  
  for (t in seq_len(T_yrs)) {
    C_t <- stan_data$C[t]
    Mc_t <- stan_data$Mc[t]
    Rc_t <- stan_data$Rc[t]
    Mm_t <- stan_data$Mm[t]
    Rm_t <- stan_data$Rm[t]
    Rcm_t <- stan_data$R_cm[t]
    
    U_spawn[t] <- if (C_t > 0 && Rc_t >= 0 && Mc_t > 0) (C_t - Rc_t + Mc_t) else 0
    u_ckmr_mig <- if (C_t > 0 && Rm_t >= 0 && Mm_t > 0) (C_t - Rm_t + Mm_t) else 0
    u_mr_cm <- if (Rcm_t >= 0 && Mm_t > 0 && Mc_t > 0) (Mm_t - Rcm_t + Mc_t) else 0
    U_mig[t] <- max(u_ckmr_mig, u_mr_cm)
  }
  
  # Return a function called once per MCMC chain by cmdstanr
  function(chain_id = 1) {
    # Target initial N_spawn safely above both U_spawn and U_mig
    target_spawn <- pmax(1500, U_spawn * 1.5, U_mig * 1.5)
    mu_spawn_init <- pmax(200, target_spawn - U_spawn) * exp(rnorm(T_yrs, 0, 0.15))
    
    # Draw simplex on [0.1, 0.9] scale and normalize
    p_raw <- c(0.10, 0.40, 0.45, 0.05) * exp(rnorm(A, 0, 0.1))
    
    list(
      log_mu_spawn = log(mu_spawn_init),
      mu_logit_s = rnorm(1, 2.0, 0.2),
      sigma_logit_s = runif(1, 0.15, 0.35),
      z_logit_s = rnorm(T_yrs, 0, 0.2),
      log_alpha = rnorm(1, 1.5, 0.15),
      beta_scaled = runif(1, 0.3, 0.6),
      sigma_proc = runif(1, 0.10, 0.25),
      mu_log_init = rnorm(1, 8.0, 0.2),
      sigma_log_init = runif(1, 0.15, 0.30),
      p_age = p_raw / sum(p_raw)
    )
  }
}


# 4. Execute in parallel & aggregate metrics
raw_results <- future_pmap_dfr(
  design_grid,
  run_one_rep,
  .options = furrr_options(seed = TRUE)
)
```

    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 38 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 24 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 12 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 31 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 16 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 18 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 18 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 11 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 7 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 9 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 15 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 34 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 92 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[10] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[15] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 15 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 18 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 10 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 6 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 254 of 4000 (6.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 999 of 4000 (25.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 2 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 10 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 11 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 37 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 7 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 384 of 4000 (10.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 8 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 36 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Warning: 19 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 8 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 71 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 12 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 13 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 6 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 6 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 6 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 62 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 62 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 7 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 12 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 6 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 16 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 133 of 4000 (3.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 3 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 17 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 29 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 25 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 18 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 10 of 4000 (0.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 26 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 21 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 820 of 4000 (20.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 34 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[8] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 71 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 13 of 4000 (0.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 68 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 19 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[16] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 39 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 11 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[10] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 19 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[8] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[8] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 10 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 10 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 31 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 18 of 4000 (0.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 945 of 4000 (24.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 1 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 32 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1000 of 4000 (25.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[9] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 51 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 176 of 4000 (4.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 113 of 4000 (3.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 955 of 4000 (24.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 37 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1000 of 4000 (25.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 16 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 42 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 57 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 3 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 8 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 103 of 4000 (3.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 4 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[8] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 30 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 62 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 18 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 20 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 36 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 243 of 4000 (6.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 2 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 28 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1000 of 4000 (25.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 12 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 5 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is -inf, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 47 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 77 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4000 (0.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 50 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 505 of 4000 (13.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 127 of 4000 (3.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1975 of 4000 (49.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 2 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 12 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 63 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Warning: 6 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 394 of 4000 (10.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 17 of 4000 (0.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 2 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 80 of 4000 (2.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1860 of 4000 (46.0%) transitions hit the maximum treedepth limit of 11.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Warning: 1 of 4 chains had an E-BFMI less than 0.3.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 44 of 4000 (1.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.
    ## 
    ## Chain 1 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 1 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 1 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 1 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 1 
    ## Chain 2 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 2 Exception: _1sex_drop_simp_ckmr_issm_model_namespace::log_prob: N_run[8] is nan, but must be greater than or equal to 0.000000 (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 89, column 2 to column 27)
    ## Chain 2 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 2 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 2 
    ## Chain 3 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 3 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 3 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 3 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 3 
    ## Chain 4 Informational Message: The current Metropolis proposal is about to be rejected because of the following issue:
    ## Chain 4 Exception: normal_lpdf: Location parameter is nan, but must be finite! (in '/var/folders/4n/289s77wj3jlgkdmd78j8kdy40000gp/T/RtmpJhojnN/model-13e8251b65c9e.stan', line 150, column 6 to column 64)
    ## Chain 4 If this warning occurs sporadically, such as for highly constrained variable types like covariance matrices, then the sampler is fine,
    ## Chain 4 but if this warning occurs often then your model may be either severely ill-conditioned or misspecified.
    ## Chain 4 
    ## Warning: 2 of 4000 (0.0%) transitions ended with a divergence.
    ## See https://mc-stan.org/misc/warnings for details.

``` r
summary_metrics <- raw_results %>%
  filter(n_divergent == 0, max_rhat < 1.01) %>%
  mutate(
    rel_err = (median - true_value) / true_value,
    covered = true_value >= `2.5%` & true_value <= `97.5%`,
    rel_width = (`97.5%` - `2.5%`) / true_value
  ) %>%
  group_by(scenario, label, param_group) %>%
  summarise(
    n_converged = n_distinct(rep_id),
    MRE = median(rel_err),
    RRMSE = sqrt(mean(rel_err^2)),
    Coverage_95 = mean(covered),
    Rel_CI_Width = median(rel_width),
    .groups = "drop"
  )



# Order scenarios cleanly from S1 (Ideal) to S8 (Worst-Case)
plot_metrics <- summary_metrics %>%
  mutate(
    scenario_label = factor(
      paste0(scenario, ": ", label),
      levels = rev(unique(paste0(scenario, ": ", label)))
    ),
    param_group = factor(
      param_group,
      levels = c("N_run", "N_spawn", "mu_logit_s", "log_alpha", "beta_scaled", "sigma_proc", "p_age"),
      labels = c("Total Run (N_run)", "Spawners (N_spawn)", "Survival (mu_logit_s)",
                 "Productivity (log_alpha)", "Density Dep. (beta)", "Process SD (sigma_proc)", "Age Comp (p_age)")
    )
  )

# Panel A: Median Relative Error (Bias)
p_mre <- ggplot(plot_metrics, aes(x = MRE * 100, y = scenario_label, color = param_group)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  geom_point(size = 2.8, position = position_dodge(width = 0.5)) +
  scale_color_viridis_d(option = "D", end = 0.9) +
  labs(
    title = "A. Relative Bias (MRE)",
    subtitle = "0% = unbiased",
    x = "Median Relative Error (%)",
    y = NULL,
    color = "Parameter"
  ) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

# Panel B: Relative Root Mean Square Error (Accuracy / Precision)
p_rrmse <- ggplot(plot_metrics, aes(x = RRMSE * 100, y = scenario_label, color = param_group)) +
  geom_point(size = 2.8, position = position_dodge(width = 0.5)) +
  scale_color_viridis_d(option = "D", end = 0.9) +
  labs(
    title = "B. Total Error (RRMSE)",
    subtitle = "Lower = higher accuracy & precision",
    x = "Relative RMSE (%)",
    y = NULL,
    color = "Parameter"
  ) +
  theme_minimal(base_size = 11) +
  theme(axis.text.y = element_blank(), panel.grid.minor = element_blank(), legend.position = "bottom")

# Panel C: 95% Credible Interval Calibration
p_cov <- ggplot(plot_metrics, aes(x = Coverage_95 * 100, y = scenario_label, color = param_group)) +
  geom_vline(xintercept = 95, linetype = "dashed", color = "grey40") +
  geom_point(size = 2.8, position = position_dodge(width = 0.5)) +
  scale_color_viridis_d(option = "D", end = 0.9) +
  # coord_cartesian(xlim = c(0, 100)) +
  labs(
    title = "C. 95% Interval Coverage",
    subtitle = "Dashed line = nominal 95%",
    x = "Empirical Coverage (%)",
    y = NULL,
    color = "Parameter"
  ) +
  theme_minimal(base_size = 11) +
  theme(axis.text.y = element_blank(), panel.grid.minor = element_blank(), legend.position = "bottom")

# Combine into a single figure
(p_mre + p_rrmse + p_cov) +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = "CKMR-ISSM Simulation Stress-Test Across 8 Scenarios",
    subtitle = "Evaluated across converged replicates (0 divergences, R-hat < 1.01)",
    theme = theme(
      plot.title = element_text(face = "bold", size = 14), 
      legend.position = "bottom"
    )
  )
```

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-4-2.png)<!-- -->

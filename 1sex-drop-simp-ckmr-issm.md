Close-Kin Mark-Recapture Integrated State Space Model (CKMR-ISSM)
================
Tyler McCraney, Northwest Indian Fisheries Commission

This is an Integrated State-Space Model (ISSM) for Chinook salmon
population dynamics. It combines Close-Kin Mark-Recapture (CKMR),
traditional Mark-Recapture (MR), and age-composition data with a Ricker
stock-recruitment process model to estimate annual adult run sizes,
pre-spawn mortality, and escapement.

##### I. Ecological Overview: What the Model Does

Each calendar year `t`, adult fish return from the ocean to spawn
$(N_{\text{run},t})$. A fraction of them survive the upstream migration
and holding period ($(s_{t}$)) to actually spawn $(N_{\text{spawn},t})$,
while the rest die before spawning
$(N_{\text{morts}, t} = N_{\text{run}, t} - N_{\text{spawn}, t})$.

Those spawners produce offspring (recruits) according to a
density-dependent Ricker curve. Those recruits then mature and return to
the river across future years according to a shared age-at-return
distribution $(p_{\text{age}})$.

##### II. Block-by-Block Breakdown

**`functions`**

- `hyper_cont_lpmf`: A custom continuous hypergeometric log probability
  mass function. Because population sizes $(N_{\text{spawn}})$ and
  $(N_{\text{run}})$ are modeled as continuous real numbers rather than
  discrete integers, standard discrete hypergeometric functions cannot
  be used. This function uses `lgamma()` to evaluate hypergeometric
  recapture probabilities smoothly so Stan’s gradient-based sampler
  (HMC/NUTS) can work.

- `safe_hyper_rng`: A custom random number generator that simulates
  hypergeometric draws via sequential Bernoulli trials
  (`bernoulli_rng`), safely handling edge cases for posterior predictive
  checks.

**`data` & `transformed data`**

- **Inputs:** Time series length (`T`), age structure (`A`, `ages`),
  genetic sampling counts (`C` = unique parents identified from juvenile
  offspring; `Mc`, `Mm` = genotyped carcasses and migrants),
  Parent-Offspring Pair matches (`Rc`, `Rm`), physical/genetic
  migrant-to-carcass recaptures (`R_cm`), and observed adult age counts
  (`age_obs`).

- **Minimum Population Bounds (transformed data):** Using basic
  set-union math $(A + B - (A \cap B))$, the model computes the exact
  minimum number of unique spawners (`U_spawn`) and unique migrants
  (`U_mig`) known to exist in year `t` from the genetic samples alone.

**`parameters` & `transformed parameters`**

- **Parameterizing Above Known Minimums:** Instead of estimating total
  spawners directly, the model estimates `log_mu_spawn` (i.e., the log
  of the unobserved spawners) and adds it to the known minimum
  (`N_spawn = U_spawn + mu_spawn`). This guarantees $(N_{\text{spawn}})$
  never drops below the number of unique fish already detected.

- **Pre-Spawn Survival & Smooth Bounding:** Pre-spawn survival $(s_{t})$
  is modeled hierarchically on the logit scale (`mu_logit_s`,
  `sigma_logit_s`, `z_logit_s`). Raw run size is
  $(N_{\text{run, raw}} = N_{\text{spawn}} / s_t)$. To smoothly enforce
  that total run size exceeds the known minimum migrants (`U_mig`)
  without introducing hard kinks that break HMC gradients, it uses a
  softplus transformation (`5.0 * log1p_exp(...)`).

- **Ricker Stock-Recruitment & Cohort Routing:** Expected recruits are
  calculated via the Ricker equation
  $(\log R = \log N_{\text{spawn}} + \log \alpha - \beta \frac{N_{\text{spawn}}}{1000})$.
  For years after `max_age`, expected run size (`log_N_run_expected`) is
  the sum (`log_sum_exp`) of returning cohorts from past brood years
  weighted by `p_age`.

**`model`**

- **Priors & Jacobian Adjustments:** Applies weakly informative priors
  to demographic parameters and a Dirichlet prior on `p_age`. Crucially,
  because the process model puts a log-normal prior on `N_run[t]` (a
  deterministic transformation of the parameter `log_mu_spawn[t]`), the
  line `target += log_mu_spawn[t] - log(N_spawn[t]) + log_jac_run[t];`
  applies the exact Jacobian adjustment required to keep the probability
  density valid under a change of variables.

- **Four-Part Integrated Likelihood:**

  1.  **Carcass CKMR:** Links `Rc` (carcass POPs) to `N_spawn` using the
      continuous hypergeometric likelihood.

  2.  **Migrating CKMR:** Links `Rm` (migrant POPs) to `N_run`.

  3.  **Migrant-to-Carcass MR:** Links `R_cm` (migrants later sampled as
      carcasses) to `N_run`, providing abundance information even in
      years without juvenile/smolt genetic data (`C`).

  4.  **Age Composition:** Fits observed adult age counts (`age_obs`) to
      the expected cohort proportions via a multinomial likelihood.

**`generated quantities`**

- Calculates total annual pre-spawn mortalities (`N_morts`), pointwise
  log-likelihoods (`log_lik`) for model comparison (e.g., LOO-CV), and
  simulated recapture counts (`Rc_rep`, `Rm_rep`, `Rcm_rep`) to check
  how well the model reproduces the observed data.

**Additional Details**

- **Numerical Stability:** Includes safeguards capping `log_mu_spawn` at
  17, clamping `log_Recruits_expected` at -50.0 to avoid $-\infty$
  underflow in the Ricker exponent, and scaling $\beta$ by 1,000.

- **Non-Centered Parameterization:** Uses `z_logit_s ~ std_normal()` to
  avoid funnel geometries in the hierarchical survival parameters.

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
  // vector[T] log_mu_spawn;
  
  // Capping at 17 (~24 million fish) prevents exp() overflow but stays uninformative
  vector<upper=17>[T] log_mu_spawn;
  
  // Pre-spawn survival parameters (hierarchical on logit scale)
  real mu_logit_s;
  real<lower=0> sigma_logit_s;
  vector[T] z_logit_s;

  // Ricker stock-recruitment parameters
  real log_alpha;
  real<lower=0, upper=10> beta_scaled; // Prevents Ricker exponent from underflowing to -Inf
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

    real raw_log_R = log(N_spawn[t]) + log_alpha - beta_scaled * (N_spawn[t] / 1000.0);
    log_Recruits_expected[t] = fmax(-50.0, raw_log_R);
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

  mu_log_init ~ normal(8.0, 3.0);
  sigma_log_init ~ exponential(2.0);

  mu_logit_s ~ normal(2.0, 1.0);
  sigma_logit_s ~ exponential(3.5);
  z_logit_s ~ std_normal();

  // Weakly informative regularizer on log unobserved spawners to keep warmup proposals bounded
  log_mu_spawn ~ normal(8.0, 3.0);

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
library(furrr)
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
    ##  [1] 123  80  66  66  57  73  72  73  -9  -9  71  78  71  83  -9  63  62  57  78
    ## [20]  94
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1] 93 66 58 60 56 61 65 67 49 -9 72 -9 63 69 -9 59 46 47 69 78
    ## 
    ## $R_cm
    ##  [1] 23 17 10 16 10 16 10  6 -9 -9 11 -9 17 11  8 13  7  3  5 15
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]   29   72   92    7
    ##  [7,]   24   74   91   11
    ##  [8,]   25   79   82   14
    ##  [9,]    0    0    0    0
    ## [10,]    0    0    0    0
    ## [11,]   20   74   94   12
    ## [12,]   25   77   87   11
    ## [13,]   16   88   92    4
    ## [14,]   23   67  101    9
    ## [15,]   20   78   93    9
    ## [16,]   17   65  112    6
    ## [17,]   15   81   95    9
    ## [18,]   12   73  109    6
    ## [19,]   25   80   88    7
    ## [20,]   17   78   96    9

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
    ##  [1] 2028 2761 3366 2865 3650 3650 3339 2906 3638 2549 3157 2874 3225 2915 3373
    ## [16] 3721 3919 4426 3020 2755
    ## 
    ## $N_spawn
    ##  [1] 1783 2423 3079 2634 3202 3283 2918 2555 3319 2194 2713 2487 2910 2599 2930
    ## [16] 3417 3185 3666 2732 2343
    ## 
    ## $s
    ##  [1] 0.8794023 0.8777561 0.9148434 0.9195033 0.8773064 0.8994517 0.8738998
    ##  [8] 0.8792977 0.9123524 0.8607177 0.8592824 0.8654247 0.9022133 0.8916888
    ## [15] 0.8687995 0.9182959 0.8126799 0.8283938 0.9046892 0.8504062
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
    ## 1     1 1000 200 200 123 93   23  2028 0.88    1783
    ## 2     2 1000 200 200  80 66   17  2761 0.88    2423
    ## 3     3 1000 200 200  66 58   10  3366 0.91    3079
    ## 4     4 1000 200 200  66 60   16  2865 0.92    2634
    ## 5     5 1000 200 200  57 56   10  3650 0.88    3202
    ## 6     6 1000 200 200  73 61   16  3650 0.90    3283
    ## 7     7 1000 200 200  72 65   10  3339 0.87    2918
    ## 8     8 1000 200 200  73 67    6  2906 0.88    2555
    ## 9     9 1000  -9 200  -9 49   -9  3638 0.91    3319
    ## 10   10   -9  -9  -9  -9 -9   -9  2549 0.86    2194
    ## 11   11 1000 200 200  71 72   11  3157 0.86    2713
    ## 12   12 1000 200  -9  78 -9   -9  2874 0.87    2487
    ## 13   13 1000 200 200  71 63   17  3225 0.90    2910
    ## 14   14 1000 200 200  83 69   11  2915 0.89    2599
    ## 15   15   -9 200 200  -9 -9    8  3373 0.87    2930
    ## 16   16 1000 200 200  63 59   13  3721 0.92    3417
    ## 17   17 1000 200 200  62 46    7  3919 0.81    3185
    ## 18   18 1000 200 200  57 47    3  4426 0.83    3666
    ## 19   19 1000 200 200  78 69    5  3020 0.90    2732
    ## 20   20 1000 200 200  94 78   15  2755 0.85    2343

``` r
# Safe initialization function
init_fun <- function(stan_data) {
  T_yrs <- stan_data$`T`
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
  
  # Return a chain-specific initializer function for cmdstanr
  function(chain_id = 1) {
    # Start N_spawn safely above both U_spawn and U_mig so hyper_cont_lpmf never hits -Inf
    target_spawn <- pmax(1500, U_spawn * 1.5, U_mig * 1.5)
    mu_spawn_init <- pmax(200, target_spawn - U_spawn) * exp(rnorm(T_yrs, 0, 0.15))
    
    # Jitter initial simplex around prior mode and normalize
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


# 1. Compile & fit the stan model
mod <- cmdstan_model("1sex-drop-simp-ckmr-issm.stan")

fit <- mod$sample(
  data = stan_data,
  parallel_chains = 4, 
  init = init_fun(stan_data),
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
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 finished in 6.5 seconds.
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 1 finished in 7.3 seconds.
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 finished in 8.4 seconds.
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 9.6 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 7.9 seconds.
    ## Total execution time: 9.7 seconds.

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
    ##  1 log_alpha      1.50   1.51   0.316   0.844    2.11    1.00    1285.
    ##  2 beta_scaled    0.473  0.477  0.112   0.241    0.688   1.00    1265.
    ##  3 sigma_proc     0.129  0.125  0.0369  0.0696   0.211   1.00    1727.
    ##  4 mu_logit_s     1.83   1.80   0.248   1.42     2.38    1.00    2515.
    ##  5 sigma_logit_s  0.173  0.132  0.148   0.00672  0.543   1.00    1558.
    ##  6 mu_log_init    8.02   8.02   0.165   7.70     8.35    1.00    2427.
    ##  7 sigma_log_init 0.321  0.283  0.156   0.143    0.732   1.00    2762.
    ##  8 p_age[1]       0.104  0.104  0.00607 0.0925   0.116   1.00    3810.
    ##  9 p_age[2]       0.381  0.381  0.00972 0.363    0.400   1.00    7572.
    ## 10 p_age[3]       0.471  0.471  0.00999 0.451    0.491   1.00    5678.
    ## 11 p_age[4]       0.0434 0.0433 0.00399 0.0359   0.0515  1.00    5318.

``` r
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
    ##  1 log_alpha            1.5  1.51   0.844    2.11   TRUE        1.00    1285.
    ##  2 beta_scaled          0.45 0.477  0.241    0.688  TRUE        1.00    1265.
    ##  3 sigma_proc           0.15 0.125  0.0696   0.211  TRUE        1.00    1727.
    ##  4 mu_logit_s           2    1.80   1.42     2.38   TRUE        1.00    2515.
    ##  5 sigma_logit_s        0.3  0.132  0.00672  0.543  TRUE        1.00    1558.
    ##  6 mu_log_init          8    8.02   7.70     8.35   TRUE        1.00    2427.
    ##  7 sigma_log_init       0.25 0.283  0.143    0.732  TRUE        1.00    2762.
    ##  8 p_age[1]             0.1  0.104  0.0925   0.116  TRUE        1.00    3810.
    ##  9 p_age[2]             0.4  0.381  0.363    0.400  TRUE        1.00    7572.
    ## 10 p_age[3]             0.45 0.471  0.451    0.491  FALSE       1.00    5678.
    ## 11 p_age[4]             0.05 0.0433 0.0359   0.0515 TRUE        1.00    5318.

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
    year = 1:stan_data$`T`,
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
      labels = c("Migration (N_run)", "Mortality (N_morts)", "Escapement (N_spawn)"), 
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
    ## 95% Credible Interval Coverage: 95.0% (57 / 60 state estimates)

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
fem_surv_offset <- 0.1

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
    ##  [1]  931 1146 1239 1226 1295 1297 1366 1234 1287   -9 1313 1305 1254 1353   -9
    ## [16] 1237 1368 1222 1352 1346
    ## 
    ## $Mc
    ##  [1] 200 200 200 200 200 200 200 200  -9  -9 200 200 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rc
    ##  [1] 131  91  94  84  83  75  70  96  -9  -9  76  78  78  75  -9 102  81  92  65
    ## [20]  82
    ## 
    ## $Mm
    ##  [1] 200 200 200 200 200 200 200 200 200  -9 200  -9 200 200 200 200 200 200 200
    ## [20] 200
    ## 
    ## $Rm
    ##  [1] 122  81  81  71  74  83  75  74  78  -9  64  -9  75  72  -9  71  61  87  59
    ## [20]  66
    ## 
    ## $R_cm
    ##  [1] 25 16  9  7  4 10  6 15 -9 -9 10 -9 12 11 11 11 13 17 10 11
    ## 
    ## $age_obs
    ##       [,1] [,2] [,3] [,4]
    ##  [1,]    0    0    0    0
    ##  [2,]    0    0    0    0
    ##  [3,]    0    0    0    0
    ##  [4,]    0    0    0    0
    ##  [5,]    0    0    0    0
    ##  [6,]   29   83   79    9
    ##  [7,]   27   77   88    8
    ##  [8,]   14   86   84   16
    ##  [9,]    0    0    0    0
    ## [10,]    0    0    0    0
    ## [11,]   31   74   81   14
    ## [12,]   18   76   95   11
    ## [13,]   25   79   89    7
    ## [14,]   29   59  105    7
    ## [15,]   16   86   83   15
    ## [16,]   14   92   88    6
    ## [17,]   29   66   96    9
    ## [18,]   25   83   84    8
    ## [19,]   20   81   88   11
    ## [20,]   26   69   96    9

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
    ##  [1] 1654 2608 3206 3169 3741 3393 4250 3291 3451 3720 4034 3877 3574 3889 2835
    ## [16] 3442 3878 2789 4183 3910
    ## 
    ## $N_spawn
    ##  [1] 1440 2338 2930 2756 3157 3105 3663 2748 3206 3316 3447 3162 2935 3556 2385
    ## [16] 2758 3582 2589 3512 3509
    ## 
    ## $s
    ##  [1] 0.8706167 0.8964724 0.9139114 0.8696750 0.8438920 0.9151194 0.8618824
    ##  [8] 0.8350046 0.9290061 0.8913978 0.8544869 0.8155791 0.8212087 0.9143739
    ## [15] 0.8412698 0.8012783 0.9236720 0.9282897 0.8395888 0.8974425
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
    ## 1     1  931 200 200 131 122   25  1654 0.87    1440
    ## 2     2 1146 200 200  91  81   16  2608 0.90    2338
    ## 3     3 1239 200 200  94  81    9  3206 0.91    2930
    ## 4     4 1226 200 200  84  71    7  3169 0.87    2756
    ## 5     5 1295 200 200  83  74    4  3741 0.84    3157
    ## 6     6 1297 200 200  75  83   10  3393 0.92    3105
    ## 7     7 1366 200 200  70  75    6  4250 0.86    3663
    ## 8     8 1234 200 200  96  74   15  3291 0.84    2748
    ## 9     9 1287  -9 200  -9  78   -9  3451 0.93    3206
    ## 10   10   -9  -9  -9  -9  -9   -9  3720 0.89    3316
    ## 11   11 1313 200 200  76  64   10  4034 0.85    3447
    ## 12   12 1305 200  -9  78  -9   -9  3877 0.82    3162
    ## 13   13 1254 200 200  78  75   12  3574 0.82    2935
    ## 14   14 1353 200 200  75  72   11  3889 0.91    3556
    ## 15   15   -9 200 200  -9  -9   11  2835 0.84    2385
    ## 16   16 1237 200 200 102  71   11  3442 0.80    2758
    ## 17   17 1368 200 200  81  61   13  3878 0.92    3582
    ## 18   18 1222 200 200  92  87   17  2789 0.93    2589
    ## 19   19 1352 200 200  65  59   10  4183 0.84    3512
    ## 20   20 1346 200 200  82  66   11  3910 0.90    3509

``` r
fit <- mod$sample(
  data = stan_data,
  init = init_fun(stan_data),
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
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 1 finished in 5.9 seconds.
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 finished in 6.4 seconds.
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 6.6 seconds.
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 2 finished in 8.0 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 6.7 seconds.
    ## Total execution time: 8.2 seconds.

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
    ##  1 log_alpha            1.5  1.65   1.20     2.07   TRUE       1.00     2392.
    ##  2 beta_scaled          0.45 0.482  0.337    0.623  TRUE       1.00     2237.
    ##  3 sigma_proc           0.15 0.123  0.0733   0.208  TRUE       1.00     2697.
    ##  4 mu_logit_s           2    2.12   1.68     2.84   TRUE       1.00     2755.
    ##  5 sigma_logit_s        0.3  0.188  0.00724  0.787  TRUE       1.00     1241.
    ##  6 mu_log_init          8    7.93   7.54     8.32   TRUE       1.00     3363.
    ##  7 sigma_log_init       0.25 0.367  0.200    0.829  TRUE       1.00     3682.
    ##  8 p_age[1]             0.1  0.117  0.105    0.130  FALSE      1.00     4543.
    ##  9 p_age[2]             0.4  0.389  0.371    0.408  TRUE       1.00     7830.
    ## 10 p_age[3]             0.45 0.444  0.424    0.463  TRUE       1.000    7913.
    ## 11 p_age[4]             0.05 0.0499 0.0418   0.0586 TRUE       1.00     6634.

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
      labels = c("Migration (N_run)", "Mortality (N_morts)", "Escapement (N_spawn)"), 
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
    ## 95% Credible Interval Coverage: 98.3% (59 / 60 state estimates)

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
mod <- cmdstan_model("1sex-drop-simp-ckmr-issm.stan")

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
    init = init_fun(sim$stan_data),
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
```

#### Wrapper Function to Simulate an Individual-Based Model (IBM) for CKMR

Parameters:

- `n_init`: *Integer*. Initial population size.

- `n_years`: *Integer*. Total years to simulate (including burn-in).

- `burn_in`: *Integer*. Years to discard before sampling begins.

- `survival_rates`” *Numeric vector*. Annual survival probabilities
  (e.g., c(juvenile, adult)).

- `fecundity`: *Numeric*. Mean offspring per reproductive adult per
  year.

- `sample_size`: *Integer*. Number of individuals sampled per year post
  burn-in.

- `lethal_sampling`: *Logical*. Whether sampled individuals are removed
  from the population.

- `seed`: *Integer*. Random seed for reproducibility (optional).

Returns a list containing:

- `samples`: Data frame of sampled individuals ( *ID*, *birth year*,
  *sample year*, *sex*, *age*).

- `pedigree`: Full pedigree table ( *ID*, *mother_ID*, *father_ID*,
  *birth_year*).

- `kin_pairs`: Identified Parent-Offspring Pairs (POPs) and Half-Sibling
  Pairs (HSPs).

- `pop_trajectory`: Annual total and adult abundance across the
  simulation.

``` r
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
```

``` r
# 4. Execute in parallel & aggregate metrics
raw_results <- future_pmap_dfr(
  design_grid,
  run_one_rep,
  .options = furrr_options(seed = TRUE)
)
```

``` r
raw_results <- readRDS(file = "raw-results.Rds")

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
      labels = c("Total Run (N_run)", "Spawners (N_spawn)", "Survival (mu_logit_s)", "Productivity (log_alpha)", "Density Dep. (beta)", "Process SD (sigma_proc)", "Age Comp (p_age)")
    )
  )

# Panel A: Median Relative Error (Bias)
p_mre <- 
  ggplot(plot_metrics, aes(x = MRE * 100, y = scenario_label, fill = param_group, shape = param_group)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey40") +
  geom_point(size = 3, position = position_dodge(width = 0.5), colour = "white") +
  scale_fill_viridis_d(option = "D", end = 0.9) +
  scale_shape_manual(values = c(21:25, 21:22)) +
  labs(
    title = "A. Relative Bias (MRE)",
    subtitle = "0% = unbiased",
    x = "Median Relative Error (%)",
    y = NULL,
    fill = "Parameter", 
    shape = "Parameter"
  ) +
  theme_minimal(base_size = 11) +
  theme(panel.grid.minor = element_blank(), legend.position = "bottom")

# Panel B: Relative Root Mean Square Error (Accuracy / Precision)
p_rrmse <- 
  ggplot(plot_metrics, aes(x = RRMSE * 100, y = scenario_label, fill = param_group, shape = param_group)) +
  geom_point(size = 3, position = position_dodge(width = 0.5), colour = "white") +
  scale_fill_viridis_d(option = "D", end = 0.9) +
  scale_shape_manual(values = c(21:25, 21:22)) +
  labs(
    title = "B. Total Error (RRMSE)",
    subtitle = "Lower = better accuracy & precision",
    x = "Relative RMSE (%)",
    y = NULL,
    fill = "Parameter", 
    shape = "Parameter"
  ) +
  theme_minimal(base_size = 11) +
  theme(axis.text.y = element_blank(), panel.grid.minor = element_blank(), legend.position = "bottom")

# Panel C: 95% Credible Interval Calibration
p_cov <- 
  ggplot(plot_metrics, aes(x = Coverage_95 * 100, y = scenario_label, fill = param_group, shape = param_group)) +
  geom_vline(xintercept = 95, linetype = "dashed", color = "grey40") +
  geom_point(size = 3, position = position_dodge(width = 0.5), colour = "white") +
  scale_fill_viridis_d(option = "D", end = 0.9) +
  scale_shape_manual(values = c(21:25, 21:22)) +
  labs(
    title = "C. 95% Interval Coverage",
    subtitle = "Dashed line = nominal 95%",
    x = "Empirical Coverage (%)",
    y = NULL,
    fill = "Parameter", 
    shape = "Parameter"
  ) +
  theme_minimal(base_size = 11) +
  theme(axis.text.y = element_blank(), panel.grid.minor = element_blank(), legend.position = "bottom")

# Combine into a single figure
p_mre + p_rrmse + p_cov +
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

![](1sex-drop-simp-ckmr-issm_files/figure-gfm/unnamed-chunk-8-1.png)<!-- -->

The model appears robust when we are mildly/moderately violating the
assumptions and(or) missing data. Not surprisingly, survival
(`mu_logit_s`) and process error (`sigma_proc`) are most affected by
violating the assumption of equal reproductive success and missing data,
respectively.

The next step is to fit the model to real data.

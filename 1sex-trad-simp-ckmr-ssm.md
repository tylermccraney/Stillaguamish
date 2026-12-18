Close-Kin Mark-Recapture State Space Model
================
Tyler McCraney, Northwest Indian Fisheries Commission

This is a One-Sex Close-Kin Mark-Recapture State Space Model for Chinook salmon with age structure. It estimates annual escapement \$N_t\$, Ricker stock-recruitment parameters, and age-at-return proportions using genetic Parent-Offspring Pairs (POPs) and carcass ages.

### How the Model Works

##### 1. Data & Boundary Condition (`data` & `transformed data`)

- **CKMR Counts (`M`, `C`, `R`):** In each return year \$`t \in \{1, \dots, T\}`\$:

  - \$M\_{t}\$: Genotyped adult carcasses *Marked* on the spawning grounds.

  - \$C\_{t}\$: Unique parents *Captured* from genotyped offspring (outmigrating smolts).

  - \$R\_{t}\$: Genotyped adult carcasses in \$M\_{t}\$ that *Recapture* a parent in \$C\_{t}\$.

- **Known Minimum Spawners (`U`):** \$C\_{t}\$ and \$M\_{t}\$ are sets of unique spawners with overlap \$R\_{t}\$. Their union is the *minimum* number of unique spawners known to exist in year \$t\$:

``` math
U_t = C_t + M_t - R_t
```

#### 2. Latent Population & Ricker Dynamics (`parameters` & `transformed parameters`)

- **Unobserved Spawners (`log_mu`):** Placing a prior directly on total spawners \$N\_{t}\$ is problematic for Stan. The model estimates the unobserved fraction \$`\mu_t = \exp~\text {log\_mu}_t`\$ so that:

``` math
N_t = U_t + \mu_t
```

<br>
<br>
<dl>

<dd>

This ensures \$N\_{t}\$ respects the known lower bound \$U\_{t}\$ while keeping the sampled parameter space unconstrained.
</dd>

</dl>

- **Ricker Stock-Recruitment:** Expected recruits \$`\hat{R}_t`\$ produced by spawners in brood year \$t\$ follow a Ricker stock-recruitment relationship:

``` math
\log~\hat{R}_{t} = \log~N_{t} + \log~\alpha - \beta_{\text{scaled}}\left(\frac{N_{t}}{1000}\right)
```

<br>
<br>
\* **Cohort Reconstruction (`log_N_expected`):** For years \$`t > \text{max\_age}`\$, expected total spawners \$`\hat{N}_t`\$ are obtained by summing expected recruits from past brood years (\$`t - \text{age}_a`\$) weighted by the shared age-at-return proportions \$`\mathbf{p} = (p_1, \dots, p_A)`\$ (`p_age`), computed on the log scale via `log_sum_exp`:

``` math
\log~\hat{N}_t = \log~\sum_{a=1}^{A} \hat{R}_{t - \text{age}_a} \, p_a
```

#### 3. Process & Observation Likelihoods (`model`)

- **Process Error:** Log total spawners \$`\log~N_t`\$ initialize from a shared prior during the burn-in years (\$`t \le \text{max\_age}`\$) and deviate from expected returns with log-normal process error \$`\sigma_{\text{proc}}`\$ thereafter:

``` math
\log~N_t \sim \begin{cases} \mathcal{N}(\mu_{\text{init}}, \sigma_{\text{init}}^2) & \text{if } t \le \text{max\_age} \\ \mathcal{N}(\log~\hat{N}_t, \sigma_{\text{proc}}^2) & \text{if } t > \text{max\_age} \end{cases}
```

<br>
<br>
\* **Jacobian Adjustment:** Because the distributional statement is placed on \$`\log~N_t`\$ rather than the sampled parameter \$`\text{log\_mu}_{t}`\$, the model applies the Jacobian adjustment:

``` math
\log~\left| \frac{d\log~N_{t}}{d\log~\mu_{t}} \right| = \log~\frac{\mu_{t}}{N_{t}} = \text{log\_mu}_{t} - \log(N_{t})
```

<br>
<br>
\* **Continuous Hypergeometric CKMR Likelihood (`hyper_cont_lpmf`):** Standard hypergeometric sampling (drawing \$M\_{t}\$ carcasses without replacement from a population of \$N\_{t}\$ containing \$C\_{t}\$ marked parents) requires an integer population size. Using the log-gamma function \$`\log~\Gamma(\cdot)`\$ instead of discrete factorials extends the log probability mass function continuously to real-valued \$N\_{t}\$:

<dl>

<dd>

``` math
\log~\mathcal{L}_{\text{CKMR}}(R_t \mid N_t, C_t, M_t) = \log~\binom{M_t}{R_t} + \log~\Gamma(N_t - M_t + 1) - \log~\Gamma(C_t - R_t + 1) - \log~\Gamma(N_t - M_t - C_t + R_t + 1) - \log~\Gamma(N_t + 1) - \log~\Gamma(C_t + 1) - \log~\Gamma(N_t - C_t + 1)
```

</dd>

</dl>

<br>
<br>
\* **Age Composition Likelihood:** For years \$`t > \text{max\_age}`\$ with sampled carcasses (\$`n_t = \sum_{a=1}^{A} y_{t,a} > 0`\$), the observed carcass age counts \$`\mathbf{y}_t = (y_{t,1}, \dots, y_{t,A})`\$ (`age_obs[t]`) follow a multinomial distribution:

``` math
\mathbf{y}_t \sim \text{Multinomial}\!\left(n_t, \mathbf{q}_t\right)
```

<br>
<br>
<dl>

<dd>

where the expected age-at-return proportions \$`\mathbf{q}_t = (q_{t,1}, \dots, q_{t,A})`\$ are computed via softmax transformation of cohort-specific expected log returns:
</dd>

</dl>

``` math
q_{t,a} = \frac{\hat{R}_{t - \text{age}_a} \, p_a}{\sum_{k=1}^{A} \hat{R}_{t - \text{age}_k} \, p_k}
```

Stan model:

``` stan
// 1sex-trad-simp-ckmr-ssm.stan
// One-Sex Carcass-Only Shared-Age State Space Model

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

  // Carcass + offspring counts per calendar year t (-9 for missing years)
  array[T] int M;                  // Genotyped carcasses
  array[T] int C;                  // Unique parents inferred from offspring
  array[T] int R;                  // Carcass parent-offspring matches

  // Observed age counts from sampled carcasses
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

  // Shared 4-class age-at-return proportions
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
  log_mu ~ normal(7.0, 2.5);
  log_alpha ~ normal(1.5, 0.7);
  beta_scaled ~ exponential(2.0);
  sigma_proc ~ exponential(4.0);

  mu_log_init ~ normal(8, 2);
  sigma_log_init ~ exponential(2.0);

  // 4-class Chinook age prior matching empirical proportions ~ (10%, 40%, 45%, 5%)
  p_age ~ dirichlet([1.0, 4.0, 4.5, 0.5]');

  // --- Process Model & Jacobian Adjustment ---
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
```

### Running the Model

The data comes from Smith et al. (2024) and consists of CKMR counts and estimates based on the Chapman estimator and redd expansion for 2008-2022. The age data comes from Stillaguamish Tribe Natural Resources. I have only extracted observations from recent years (2017-2025) but that is okay because the model collapses it into a simplex.

``` r
library(cmdstanr)
library(posterior)
library(tidyverse)

# import age data
(
sage <- 
  readRDS("../data/by17_by25.rds") |> 
  bind_rows(.id = "brood_year") |>
  group_by(brood_year, age) |> 
  count() |> 
  ungroup() |> 
  pivot_wider(names_from = age, names_prefix = "age", values_from = n) |> 
  rowwise() |>
  mutate(`age5+` = sum(age5, age6, na.rm = TRUE), brood_year = as.integer(brood_year)) |> 
  select(brood_year, age2, age3, age4, `age5+`) |> 
  as.data.frame()
)
```

    ##   brood_year age2 age3 age4 age5+
    ## 1       2017   12   49   36     7
    ## 2       2019    5   57   28     2
    ## 3       2020   13   14   26     2
    ## 4       2021    7   49   44     3
    ## 5       2022    7  127  117     7
    ## 6       2023   14   50   77     8
    ## 7       2024    9   38   55     1
    ## 8       2025   33   79  109     9

``` r
round(colSums(sage[-1])/sum(colSums(sage[-1])), 2)
```

    ##  age2  age3  age4 age5+ 
    ##  0.09  0.42  0.45  0.04

``` r
age_dat <- 
  tibble(
    brood_year = c(2008:2016, 2018), 
    age2 = rep(0L, 10), 
    age3 = rep(0L, 10), 
    age4 = rep(0L, 10), 
    `age5+` = rep(0L, 10))

(
age_mat <- 
  bind_rows(age_dat, sage[1:5, ]) |> 
  arrange(brood_year) |> 
  column_to_rownames("brood_year") |> 
  as.matrix()
)
```

    ##      age2 age3 age4 age5+
    ## 2008    0    0    0     0
    ## 2009    0    0    0     0
    ## 2010    0    0    0     0
    ## 2011    0    0    0     0
    ## 2012    0    0    0     0
    ## 2013    0    0    0     0
    ## 2014    0    0    0     0
    ## 2015    0    0    0     0
    ## 2016    0    0    0     0
    ## 2017   12   49   36     7
    ## 2018    0    0    0     0
    ## 2019    5   57   28     2
    ## 2020   13   14   26     2
    ## 2021    7   49   44     3
    ## 2022    7  127  117     7

``` r
# import Data (2008-2022)
(
dat <- 
  read_tsv("Smith_et_al_2024_tab3.txt") |>
  select(-G, -N_hyp_CV) |> 
  as.data.frame()
)
```

    ##      BY   M   C  R N_hyp N_redd
    ## 1  2008  72 468 19  1711   1671
    ## 2  2009 147 703 83  1239   1001
    ## 3  2010  54 334 21   837    783
    ## 4  2011 112 854 58  1637   1017
    ## 5  2012 164 855 78  1787   1534
    ## 6  2013 211 404 85   997    854
    ## 7  2014  61 121 17   419    432
    ## 8  2015  49  75  9   379    459
    ## 9  2016  63 345 20  1053    861
    ## 10 2017 194 301 54  1070   1075
    ## 11 2018  64 333 18   966    665
    ## 12 2019  94 357 35   944    503
    ## 13 2020  58 611 24  1443    702
    ## 14 2021 106 560 37  1579    555
    ## 15 2022 280 502 90  1530   1407

``` r
# compile Stan model
mod <- cmdstan_model("../Stillaguamish/1sex-trad-simp-ckmr-ssm.stan")

(
stan_data <- 
  list(
    `T` = nrow(dat),
    A = 4,
    ages = 2:5,
    max_age = 5,
    C = as.integer(dat$C),
    M = as.integer(dat$M),
    R = as.integer(dat$R),
    age_obs = age_mat)
)
```

    ## $T
    ## [1] 15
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
    ##  [1] 468 703 334 854 855 404 121  75 345 301 333 357 611 560 502
    ## 
    ## $M
    ##  [1]  72 147  54 112 164 211  61  49  63 194  64  94  58 106 280
    ## 
    ## $R
    ##  [1] 19 83 21 58 78 85 17  9 20 54 18 35 24 37 90
    ## 
    ## $age_obs
    ##      age2 age3 age4 age5+
    ## 2008    0    0    0     0
    ## 2009    0    0    0     0
    ## 2010    0    0    0     0
    ## 2011    0    0    0     0
    ## 2012    0    0    0     0
    ## 2013    0    0    0     0
    ## 2014    0    0    0     0
    ## 2015    0    0    0     0
    ## 2016    0    0    0     0
    ## 2017   12   49   36     7
    ## 2018    0    0    0     0
    ## 2019    5   57   28     2
    ## 2020   13   14   26     2
    ## 2021    7   49   44     3
    ## 2022    7  127  117     7

``` r
# fit via cmdstanr
fit_ssm <- mod$sample(
  data = stan_data,
  chains = 4,
  parallel_chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.999,
  max_treedepth = 10)
```

    ## Running MCMC with 4 parallel chains...
    ## 
    ## Chain 1 Iteration:    1 / 2000 [  0%]  (Warmup) 
    ## Chain 1 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:    1 / 2000 [  0%]  (Warmup) 
    ## Chain 2 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 2 Iteration:  200 / 2000 [ 10%]  (Warmup)

    ## Chain 3 Iteration:    1 / 2000 [  0%]  (Warmup) 
    ## Chain 3 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:    1 / 2000 [  0%]  (Warmup) 
    ## Chain 4 Iteration:  100 / 2000 [  5%]  (Warmup) 
    ## Chain 4 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 1 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 2 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 3 Iteration:  200 / 2000 [ 10%]  (Warmup) 
    ## Chain 3 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 3 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 4 Iteration:  300 / 2000 [ 15%]  (Warmup) 
    ## Chain 4 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  400 / 2000 [ 20%]  (Warmup) 
    ## Chain 1 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 1 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 2 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 2 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 3 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  500 / 2000 [ 25%]  (Warmup) 
    ## Chain 4 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 4 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 1 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 2 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 2 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 2 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 3 Iteration:  600 / 2000 [ 30%]  (Warmup) 
    ## Chain 3 Iteration:  700 / 2000 [ 35%]  (Warmup) 
    ## Chain 4 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 4 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 1 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 1 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 2 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 2 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 3 Iteration:  800 / 2000 [ 40%]  (Warmup) 
    ## Chain 3 Iteration:  900 / 2000 [ 45%]  (Warmup) 
    ## Chain 4 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 4 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 1 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 1 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 2 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 2 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 3 Iteration: 1000 / 2000 [ 50%]  (Warmup) 
    ## Chain 3 Iteration: 1001 / 2000 [ 50%]  (Sampling) 
    ## Chain 4 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 4 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 1 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 1 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 2 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 2 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1100 / 2000 [ 55%]  (Sampling) 
    ## Chain 4 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 4 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 1 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 2 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 Iteration: 1200 / 2000 [ 60%]  (Sampling) 
    ## Chain 3 Iteration: 1300 / 2000 [ 65%]  (Sampling) 
    ## Chain 4 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 4 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 4 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 2 finished in 0.8 seconds.
    ## Chain 1 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 1 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 1 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 1400 / 2000 [ 70%]  (Sampling) 
    ## Chain 4 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 4 finished in 0.9 seconds.
    ## Chain 1 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 Iteration: 1500 / 2000 [ 75%]  (Sampling) 
    ## Chain 3 Iteration: 1600 / 2000 [ 80%]  (Sampling) 
    ## Chain 1 finished in 1.0 seconds.
    ## Chain 3 Iteration: 1700 / 2000 [ 85%]  (Sampling) 
    ## Chain 3 Iteration: 1800 / 2000 [ 90%]  (Sampling) 
    ## Chain 3 Iteration: 1900 / 2000 [ 95%]  (Sampling) 
    ## Chain 3 Iteration: 2000 / 2000 [100%]  (Sampling) 
    ## Chain 3 finished in 1.4 seconds.
    ## 
    ## All 4 chains finished successfully.
    ## Mean chain execution time: 1.0 seconds.
    ## Total execution time: 1.4 seconds.

``` r
# check HMC diagnostics (should show 0 divergences)
fit_ssm$diagnostic_summary()
```

    ## $num_divergent
    ## [1] 0 1 0 0
    ## 
    ## $num_max_treedepth
    ## [1] 0 0 0 0
    ## 
    ## $ebfmi
    ## [1] 0.9176067 1.0027676 1.0108664 0.9876378

``` r
# extract and summarize draws in exact format
N_draws <- fit_ssm$draws("N", format = "draws_matrix")


(
fit_summary <- 
  data.frame(
    year = dat$BY,
    number_observed = dat$C - dat$R + dat$M,
    N = apply(N_draws, 2, median) |> round(),
    N_L95 = apply(N_draws, 2, quantile, 0.025) |> round(),
    N_U95 = apply(N_draws, 2, quantile, 0.975) |> round(),
    N_Chapman = dat$N_hyp, 
    N_redd = dat$N_redd)
)
```

    ##       year number_observed    N N_L95 N_U95 N_Chapman N_redd
    ## N[1]  2008             521 1663  1286  2354      1711   1671
    ## N[2]  2009             767 1274  1129  1480      1239   1001
    ## N[3]  2010             367 1095   742  1586       837    783
    ## N[4]  2011             908 1672  1440  2022      1637   1017
    ## N[5]  2012             941 1732  1523  2015      1787   1534
    ## N[6]  2013             530 1019   892  1195       997    854
    ## N[7]  2014             165  558   373   921       419    432
    ## N[8]  2015             115  560   327  1127       379    459
    ## N[9]  2016             388  982   773  1395      1053    861
    ## N[10] 2017             441 1135   927  1416      1070   1075
    ## N[11] 2018             379 1021   810  1403       966    665
    ## N[12] 2019             416 1000   801  1256       944    503
    ## N[13] 2020             645 1670  1211  2398      1443    702
    ## N[14] 2021             629 1540  1262  1967      1579    555
    ## N[15] 2022             692 1538  1337  1796      1530   1407

``` r
ggplot(fit_summary, aes(x = year)) +
  geom_col(aes(y = N_redd, fill = "N_redd"), width = 0.5) +
  geom_pointrange(aes(y = N, ymin = N_L95, ymax = N_U95, shape = "N"), fill = "white") +
  geom_point(aes(y = N_Chapman, shape = "N_Chapman"), size =3, stroke = 1, colour = "darkblue") +
  scale_shape_manual(values = c(N = 21, N_Chapman = 4), name = NULL) +
  scale_fill_manual(values = c(N_redd = "gray"), name = NULL) +
  labs(y = "Escapement (N)", x = NULL, title = "Hypergeometric Lincoln-Petersen CKMR State Space Model") +
  theme(panel.grid.major.x = element_blank(), panel.grid.minor.x = element_blank(), legend.position = "bottom")
```

![](1sex-trad-simp-ckmr-ssm_files/figure-gfm/unnamed-chunk-1-1.png)<!-- -->

### References

Smith, Seth R., Garrett J. McKinney, Maureen P. Small, et al. 2024. *2022 Brood Year Report: Abundance Estimates for Stillaguamish River Chinook Salmon Using Trans-Generational Genetic Mark Recapture*. Washington Department of Fish and Wildlife.

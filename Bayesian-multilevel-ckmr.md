Bayesian Multilevel CKMR Model
================
Tyler McCraney

``` r
library(tidyverse)
library(brms)

# Import Data (2008-2022)
dat <- 
  read.table(
    "~/Google Drive/My Drive/Stillaguamish/BayesianCKMR/Smith_et_al_2024_tab3.txt", 
    header=TRUE)

# Center for numerical stability
dat <- mutate(dat, Year=BY-2015, Time=BY-2007)

dat
```

    ##      BY   M    G   C  R N_hyp N_hyp_CV N_redd Year Time
    ## 1  2008  72  744 468 19  1711     0.18   1671   -7    1
    ## 2  2009 147 1194 703 83  1239     0.07   1001   -6    2
    ## 3  2010  54  515 334 21   837     0.16    783   -5    3
    ## 4  2011 112 1435 854 58  1637     0.06   1017   -4    4
    ## 5  2012 164 1109 855 78  1787     0.08   1534   -3    5
    ## 6  2013 211 1141 404 85   997     0.09    854   -2    6
    ## 7  2014  61  171 121 17   419     0.18    432   -1    7
    ## 8  2015  49   92  75  9   379     0.25    459    0    8
    ## 9  2016  63  879 345 20  1053     0.17    861    1    9
    ## 10 2017 194  473 301 54  1070     0.10   1075    2   10
    ## 11 2018  64  428 333 18   966     0.18    665    3   11
    ## 12 2019  94  601 357 35   944     0.12    503    4   12
    ## 13 2020  58  809 611 24  1443     0.15    702    5   13
    ## 14 2021 106  782 560 37  1579     0.12    555    6   14
    ## 15 2022 280  598 502 90  1530     0.08   1407    7   15

``` r
# Define smooth Hypergeometric family (mu = UNOBSERVED individuals > 0)
lp_hyp <- custom_family(
  name="lp_hyp",
  dpars="mu",
  links="log",
  type="int",
  vars=c("vint1[n]", "vint2[n]")
)

stan_hyp <- "
  real lp_hyp_lpmf(int R, real mu, int C, int M) {
    // Total population N = observed unique individuals + unobserved (mu)
    real U = C - R + M;
    real N = U + mu;
    real log_choose_M_R = lchoose(M, R);
    real log_choose_NM_CR = lgamma(N - M + 1) - lgamma(C - R + 1) - lgamma(N - M - C + R + 1);
    real log_choose_N_C = lgamma(N + 1) - lgamma(C + 1) - lgamma(N - C + 1);
    return log_choose_M_R + log_choose_NM_CR - log_choose_N_C;
  }
"
stanvars <- stanvar(scode=stan_hyp, block="functions")


# fit intercept-only model
fit <- brm(
  formula=R|vint(C, M) ~ 1,
  data=dat,
  family=lp_hyp,
  stanvars=stanvars,
  iter=4000,
  warmup=2000, 
  # init=0,
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 1).
    ## Chain 1: 
    ## Chain 1: Gradient evaluation took 1.6e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.16 seconds.
    ## Chain 1: Adjust your expectations accordingly!
    ## Chain 1: 
    ## Chain 1: 
    ## Chain 1: Iteration:    1 / 4000 [  0%]  (Warmup)
    ## Chain 1: Iteration:  400 / 4000 [ 10%]  (Warmup)
    ## Chain 1: Iteration:  800 / 4000 [ 20%]  (Warmup)
    ## Chain 1: Iteration: 1200 / 4000 [ 30%]  (Warmup)
    ## Chain 1: Iteration: 1600 / 4000 [ 40%]  (Warmup)
    ## Chain 1: Iteration: 2000 / 4000 [ 50%]  (Warmup)
    ## Chain 1: Iteration: 2001 / 4000 [ 50%]  (Sampling)
    ## Chain 1: Iteration: 2400 / 4000 [ 60%]  (Sampling)
    ## Chain 1: Iteration: 2800 / 4000 [ 70%]  (Sampling)
    ## Chain 1: Iteration: 3200 / 4000 [ 80%]  (Sampling)
    ## Chain 1: Iteration: 3600 / 4000 [ 90%]  (Sampling)
    ## Chain 1: Iteration: 4000 / 4000 [100%]  (Sampling)
    ## Chain 1: 
    ## Chain 1:  Elapsed Time: 0.032 seconds (Warm-up)
    ## Chain 1:                0.025 seconds (Sampling)
    ## Chain 1:                0.057 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 3e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.03 seconds.
    ## Chain 2: Adjust your expectations accordingly!
    ## Chain 2: 
    ## Chain 2: 
    ## Chain 2: Iteration:    1 / 4000 [  0%]  (Warmup)
    ## Chain 2: Iteration:  400 / 4000 [ 10%]  (Warmup)
    ## Chain 2: Iteration:  800 / 4000 [ 20%]  (Warmup)
    ## Chain 2: Iteration: 1200 / 4000 [ 30%]  (Warmup)
    ## Chain 2: Iteration: 1600 / 4000 [ 40%]  (Warmup)
    ## Chain 2: Iteration: 2000 / 4000 [ 50%]  (Warmup)
    ## Chain 2: Iteration: 2001 / 4000 [ 50%]  (Sampling)
    ## Chain 2: Iteration: 2400 / 4000 [ 60%]  (Sampling)
    ## Chain 2: Iteration: 2800 / 4000 [ 70%]  (Sampling)
    ## Chain 2: Iteration: 3200 / 4000 [ 80%]  (Sampling)
    ## Chain 2: Iteration: 3600 / 4000 [ 90%]  (Sampling)
    ## Chain 2: Iteration: 4000 / 4000 [100%]  (Sampling)
    ## Chain 2: 
    ## Chain 2:  Elapsed Time: 0.03 seconds (Warm-up)
    ## Chain 2:                0.029 seconds (Sampling)
    ## Chain 2:                0.059 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 3e-06 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.03 seconds.
    ## Chain 3: Adjust your expectations accordingly!
    ## Chain 3: 
    ## Chain 3: 
    ## Chain 3: Iteration:    1 / 4000 [  0%]  (Warmup)
    ## Chain 3: Iteration:  400 / 4000 [ 10%]  (Warmup)
    ## Chain 3: Iteration:  800 / 4000 [ 20%]  (Warmup)
    ## Chain 3: Iteration: 1200 / 4000 [ 30%]  (Warmup)
    ## Chain 3: Iteration: 1600 / 4000 [ 40%]  (Warmup)
    ## Chain 3: Iteration: 2000 / 4000 [ 50%]  (Warmup)
    ## Chain 3: Iteration: 2001 / 4000 [ 50%]  (Sampling)
    ## Chain 3: Iteration: 2400 / 4000 [ 60%]  (Sampling)
    ## Chain 3: Iteration: 2800 / 4000 [ 70%]  (Sampling)
    ## Chain 3: Iteration: 3200 / 4000 [ 80%]  (Sampling)
    ## Chain 3: Iteration: 3600 / 4000 [ 90%]  (Sampling)
    ## Chain 3: Iteration: 4000 / 4000 [100%]  (Sampling)
    ## Chain 3: 
    ## Chain 3:  Elapsed Time: 0.032 seconds (Warm-up)
    ## Chain 3:                0.032 seconds (Sampling)
    ## Chain 3:                0.064 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 3e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.03 seconds.
    ## Chain 4: Adjust your expectations accordingly!
    ## Chain 4: 
    ## Chain 4: 
    ## Chain 4: Iteration:    1 / 4000 [  0%]  (Warmup)
    ## Chain 4: Iteration:  400 / 4000 [ 10%]  (Warmup)
    ## Chain 4: Iteration:  800 / 4000 [ 20%]  (Warmup)
    ## Chain 4: Iteration: 1200 / 4000 [ 30%]  (Warmup)
    ## Chain 4: Iteration: 1600 / 4000 [ 40%]  (Warmup)
    ## Chain 4: Iteration: 2000 / 4000 [ 50%]  (Warmup)
    ## Chain 4: Iteration: 2001 / 4000 [ 50%]  (Sampling)
    ## Chain 4: Iteration: 2400 / 4000 [ 60%]  (Sampling)
    ## Chain 4: Iteration: 2800 / 4000 [ 70%]  (Sampling)
    ## Chain 4: Iteration: 3200 / 4000 [ 80%]  (Sampling)
    ## Chain 4: Iteration: 3600 / 4000 [ 90%]  (Sampling)
    ## Chain 4: Iteration: 4000 / 4000 [100%]  (Sampling)
    ## Chain 4: 
    ## Chain 4:  Elapsed Time: 0.033 seconds (Warm-up)
    ## Chain 4:                0.025 seconds (Sampling)
    ## Chain 4:                0.058 seconds (Total)
    ## Chain 4:

``` r
fit
```

    ##  Family: lp_hyp 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 4000; warmup = 2000; thin = 1;
    ##          total post-warmup draws = 8000
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.51      0.06     6.40     6.62 1.00     2088     2056
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-1.png)<!-- -->

``` r
# fit random intercept model
fit_re <- brm(
  formula=R|vint(C, M) ~ 1 + (1|BY),
  data=dat,
  family=lp_hyp,
  stanvars=stanvars,
  prior=c(prior(exponential(3), class="sd")),
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 1).
    ## Chain 1: 
    ## Chain 1: Gradient evaluation took 2.8e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.28 seconds.
    ## Chain 1: Adjust your expectations accordingly!
    ## Chain 1: 
    ## Chain 1: 
    ## Chain 1: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 1: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 1: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 1: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 1: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 1: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 1: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 1: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 1: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 1: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 1: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 1: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 1: 
    ## Chain 1:  Elapsed Time: 0.166 seconds (Warm-up)
    ## Chain 1:                0.106 seconds (Sampling)
    ## Chain 1:                0.272 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 5e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.05 seconds.
    ## Chain 2: Adjust your expectations accordingly!
    ## Chain 2: 
    ## Chain 2: 
    ## Chain 2: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 2: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 2: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 2: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 2: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 2: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 2: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 2: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 2: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 2: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 2: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 2: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 2: 
    ## Chain 2:  Elapsed Time: 0.127 seconds (Warm-up)
    ## Chain 2:                0.161 seconds (Sampling)
    ## Chain 2:                0.288 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 4e-06 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.04 seconds.
    ## Chain 3: Adjust your expectations accordingly!
    ## Chain 3: 
    ## Chain 3: 
    ## Chain 3: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 3: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 3: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 3: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 3: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 3: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 3: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 3: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 3: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 3: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 3: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 3: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 3: 
    ## Chain 3:  Elapsed Time: 0.13 seconds (Warm-up)
    ## Chain 3:                0.103 seconds (Sampling)
    ## Chain 3:                0.233 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 5e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.05 seconds.
    ## Chain 4: Adjust your expectations accordingly!
    ## Chain 4: 
    ## Chain 4: 
    ## Chain 4: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 4: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 4: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 4: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 4: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 4: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 4: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 4: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 4: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 4: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 4: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 4: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 4: 
    ## Chain 4:  Elapsed Time: 0.156 seconds (Warm-up)
    ## Chain 4:                0.093 seconds (Sampling)
    ## Chain 4:                0.249 seconds (Total)
    ## Chain 4:

``` r
fit_re
```

    ##  Family: lp_hyp 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 + (1 | BY) 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 2000; warmup = 1000; thin = 1;
    ##          total post-warmup draws = 4000
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     0.29      0.11     0.11     0.53 1.00     1371     1760
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.27     6.68 1.00     1393     1832
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_re)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-2.png)<!-- -->

``` r
# fit random intercept model w/ smooth spline
fit_spline <- brm(
  formula=R|vint(C, M) ~ 1 + s(Year, k=4) + (1|BY),
  data=dat,
  family=lp_hyp,
  stanvars=stanvars,
  prior=c(
    prior(exponential(3), class="sd"),
    prior(exponential(3), class="sds")),
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 1).
    ## Chain 1: 
    ## Chain 1: Gradient evaluation took 3.7e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.37 seconds.
    ## Chain 1: Adjust your expectations accordingly!
    ## Chain 1: 
    ## Chain 1: 
    ## Chain 1: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 1: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 1: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 1: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 1: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 1: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 1: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 1: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 1: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 1: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 1: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 1: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 1: 
    ## Chain 1:  Elapsed Time: 0.281 seconds (Warm-up)
    ## Chain 1:                0.127 seconds (Sampling)
    ## Chain 1:                0.408 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 5e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.05 seconds.
    ## Chain 2: Adjust your expectations accordingly!
    ## Chain 2: 
    ## Chain 2: 
    ## Chain 2: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 2: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 2: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 2: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 2: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 2: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 2: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 2: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 2: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 2: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 2: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 2: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 2: 
    ## Chain 2:  Elapsed Time: 0.238 seconds (Warm-up)
    ## Chain 2:                0.217 seconds (Sampling)
    ## Chain 2:                0.455 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 5e-06 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.05 seconds.
    ## Chain 3: Adjust your expectations accordingly!
    ## Chain 3: 
    ## Chain 3: 
    ## Chain 3: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 3: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 3: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 3: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 3: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 3: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 3: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 3: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 3: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 3: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 3: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 3: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 3: 
    ## Chain 3:  Elapsed Time: 0.21 seconds (Warm-up)
    ## Chain 3:                0.12 seconds (Sampling)
    ## Chain 3:                0.33 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 6e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.06 seconds.
    ## Chain 4: Adjust your expectations accordingly!
    ## Chain 4: 
    ## Chain 4: 
    ## Chain 4: Iteration:    1 / 2000 [  0%]  (Warmup)
    ## Chain 4: Iteration:  200 / 2000 [ 10%]  (Warmup)
    ## Chain 4: Iteration:  400 / 2000 [ 20%]  (Warmup)
    ## Chain 4: Iteration:  600 / 2000 [ 30%]  (Warmup)
    ## Chain 4: Iteration:  800 / 2000 [ 40%]  (Warmup)
    ## Chain 4: Iteration: 1000 / 2000 [ 50%]  (Warmup)
    ## Chain 4: Iteration: 1001 / 2000 [ 50%]  (Sampling)
    ## Chain 4: Iteration: 1200 / 2000 [ 60%]  (Sampling)
    ## Chain 4: Iteration: 1400 / 2000 [ 70%]  (Sampling)
    ## Chain 4: Iteration: 1600 / 2000 [ 80%]  (Sampling)
    ## Chain 4: Iteration: 1800 / 2000 [ 90%]  (Sampling)
    ## Chain 4: Iteration: 2000 / 2000 [100%]  (Sampling)
    ## Chain 4: 
    ## Chain 4:  Elapsed Time: 0.265 seconds (Warm-up)
    ## Chain 4:                0.139 seconds (Sampling)
    ## Chain 4:                0.404 seconds (Total)
    ## Chain 4:

``` r
fit_spline
```

    ##  Family: lp_hyp 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 + s(Year, k = 4) + (1 | BY) 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 2000; warmup = 1000; thin = 1;
    ##          total post-warmup draws = 4000
    ## 
    ## Smoothing Spline Hyperparameters:
    ##              Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sds(sYear_1)     0.42      0.38     0.01     1.41 1.00     1655     1853
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     0.27      0.12     0.05     0.52 1.00     1101      844
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.29     6.67 1.00     1600     2151
    ## sYear_1       0.49      0.90    -1.52     2.23 1.00     1636     1360
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_spline)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-3.png)<!-- -->

``` r
# recover total population draws N_t = U_t + N_unobs_t
N_unobs_draws <- exp(posterior_linpred(fit))

N_unobs_draws_re <- exp(posterior_linpred(fit_re))

N_unobs_draws_spline <- exp(posterior_linpred(fit_spline))

U_vec <- dat$C - dat$R + dat$M

N_total_draws <- sweep(N_unobs_draws, 2, U_vec, "+")

N_total_draws_re <- sweep(N_unobs_draws_re, 2, U_vec, "+")

N_total_draws_spline <- sweep(N_unobs_draws_spline, 2, U_vec, "+")


(
  summary_null <- data.frame(
    year=dat$BY,
    observed_min=U_vec,
    N_median=apply(N_total_draws, 2, median) |> round(),
    N_low95 =apply(N_total_draws, 2, quantile, 0.025) |> round(),
    N_high95=apply(N_total_draws, 2, quantile, 0.975) |> round())
)
```

    ##    year observed_min N_median N_low95 N_high95
    ## 1  2008          521     1192    1123     1268
    ## 2  2009          767     1438    1369     1514
    ## 3  2010          367     1038     969     1114
    ## 4  2011          908     1579    1510     1655
    ## 5  2012          941     1612    1543     1688
    ## 6  2013          530     1201    1132     1277
    ## 7  2014          165      836     767      912
    ## 8  2015          115      786     717      862
    ## 9  2016          388     1059     990     1135
    ## 10 2017          441     1112    1043     1188
    ## 11 2018          379     1050     981     1126
    ## 12 2019          416     1087    1018     1163
    ## 13 2020          645     1316    1247     1392
    ## 14 2021          629     1300    1231     1376
    ## 15 2022          692     1363    1294     1439

``` r
(
  summary_re <- data.frame(
    year=dat$BY,
    observed_min=U_vec,
    N_median=apply(N_total_draws_re, 2, median) |> round(),
    N_low95 =apply(N_total_draws_re, 2, quantile, 0.025) |> round(),
    N_high95=apply(N_total_draws_re, 2, quantile, 0.975) |> round())
)
```

    ##    year observed_min N_median N_low95 N_high95
    ## 1  2008          521     1427    1138     1950
    ## 2  2009          767     1297    1151     1479
    ## 3  2010          367      948     731     1214
    ## 4  2011          908     1616    1422     1895
    ## 5  2012          941     1729    1542     2017
    ## 6  2013          530     1049     921     1210
    ## 7  2014          165      623     417      885
    ## 8  2015          115      640     394      935
    ## 9  2016          388     1065     840     1407
    ## 10 2017          441     1087     924     1304
    ## 11 2018          379     1104     868     1482
    ## 12 2019          416     1009     826     1236
    ## 13 2020          645     1379    1153     1758
    ## 14 2021          629     1461    1231     1842
    ## 15 2022          692     1502    1326     1747

``` r
(
  summary_spline <- data.frame(
    year=dat$BY,
    observed_min=U_vec,
    N_median=apply(N_total_draws_spline, 2, median) |> round(),
    N_low95 =apply(N_total_draws_spline, 2, quantile, 0.025) |> round(),
    N_high95=apply(N_total_draws_spline, 2, quantile, 0.975) |> round())
)
```

    ##    year observed_min N_median N_low95 N_high95
    ## 1  2008          521     1374    1078     1947
    ## 2  2009          767     1292    1143     1481
    ## 3  2010          367      926     726     1198
    ## 4  2011          908     1585    1412     1854
    ## 5  2012          941     1699    1510     1980
    ## 6  2013          530     1042     918     1194
    ## 7  2014          165      620     417      856
    ## 8  2015          115      629     387      911
    ## 9  2016          388     1054     843     1389
    ## 10 2017          441     1088     922     1310
    ## 11 2018          379     1108     883     1475
    ## 12 2019          416     1032     838     1280
    ## 13 2020          645     1421    1175     1816
    ## 14 2021          629     1503    1262     1879
    ## 15 2022          692     1539    1345     1797

``` r
posterior_predict_lp_hyp <- function(i, prep, ...){
  mu <- brms::get_dpar(prep, "mu", i=i)
  R <- prep$data$Y[i]
  C <- prep$data$vint1[i]
  M <- prep$data$vint2[i]
  N <- round(C-R+M+mu)
  rhyper(nn=length(mu), m=C, n=N-C, k=M)}

posterior_epred_lp_hyp <- function(prep){
  brms::get_dpar(prep, "mu")}

# Pointwise log-likelihood function required by brms::loo()
log_lik_lp_hyp <- function(i, prep) {
  mu <- brms::get_dpar(prep, "mu", i=i)
  R <- prep$data$Y[i]
  C <- prep$data$vint1[i]
  M <- prep$data$vint2[i]
  U <- C-R+M
  N <- U+mu
  log_choose_M_R <- lchoose(M, R)
  log_choose_NM_CR <- lgamma(N-M+1)-lgamma(C-R+1)-lgamma(N-M-C+R+1)
  log_choose_N_C <- lgamma(N+1)-lgamma(C+1)-lgamma(N-C+1)
  return(log_choose_M_R+log_choose_NM_CR-log_choose_N_C)}

# compute LOO-CV for each model
fit <- add_criterion(fit, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)
  
fit_re <- add_criterion(fit_re, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

fit_spline <- add_criterion(fit_spline, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

# compare predictive accuracy
loo_compare(fit, fit_re, fit_spline, criterion="loo")
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_re       0.0     0.0      NA                    
    ##  fit_spline      -0.8     1.5    0.70   N < 100          
    ##         fit      -5.2     2.8    0.97   N < 100

``` r
loo_compare(fit, fit_re, fit_spline, criterion="waic")
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_re       0.0     0.0      NA                    
    ##  fit_spline      -0.4     1.1    0.63   N < 100          
    ##         fit      -7.0     2.9    0.99   N < 100

``` r
# 
plot_df_re <- 
  mutate(
    dat,
    observed_min=U_vec,
    chapman_est=((M+1)*(C+1)/(R+1))-1,
    N_mean=apply(N_total_draws_re, 2, mean),
    N_low50=apply(N_total_draws_re, 2, quantile, 0.25),
    N_high50=apply(N_total_draws_re, 2, quantile, 0.75),
    N_low95=apply(N_total_draws_re, 2, quantile, 0.025),
    N_high95=apply(N_total_draws_re, 2, quantile, 0.975))

ggplot(plot_df_re, aes(x=BY)) +
  geom_col(aes(y=N_redd, color="Redd-Based Estimate"), fill="grey85", width=0.5) +
  geom_pointrange(aes(y=N_mean, ymin=N_low95, ymax=N_high95, color="Posterior mean w/ 95% CI"), shape=21, fill="white") +
  geom_point(aes(y=chapman_est, shape="Chapman Point Estimate"), color="black", size=2.5, stroke=1) +
  scale_x_continuous(breaks=seq(2008, 2022, by=2)) +
  scale_fill_manual(name=NULL, values=c("Posterior mean w/ 95% CI"="#2b8cbe", "Redd-Based Estimate"="grey85"), aesthetics=c("colour", "fill")) +
  scale_shape_manual(name=NULL, values=c("Chapman Point Estimate"=4)) +
  labs(
    title="Hypergeometric Lincoln-Petersen with Partial Pooling of Variance",
    x=NULL,
    y="Escapement (N)") +
  theme_minimal(base_size=13) +
  theme(
    legend.position="bottom",
    panel.grid.major.x=element_blank(), 
    panel.grid.minor.x=element_blank())
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-4.png)<!-- -->

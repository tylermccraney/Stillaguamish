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
lp_hyper_smooth <- custom_family(
  name="lp_hyper_smooth",
  dpars="mu",
  links="log",
  type="int",
  vars=c("vint1[n]", "vint2[n]")
)

stan_hyper_smooth <- "
  real lp_hyper_smooth_lpmf(int R, real mu, int C, int M) {
    // Total population N = observed unique individuals + unobserved (mu)
    real U = C - R + M;
    real N = U + mu;
    real log_choose_M_R = lchoose(M, R);
    real log_choose_NM_CR = lgamma(N - M + 1) - lgamma(C - R + 1) - lgamma(N - M - C + R + 1);
    real log_choose_N_C = lgamma(N + 1) - lgamma(C + 1) - lgamma(N - C + 1);
    return log_choose_M_R + log_choose_NM_CR - log_choose_N_C;
  }
"
stanvars <- stanvar(scode=stan_hyper_smooth, block="functions")


# fit intercept-only model
fit <- brm(
  formula=R|vint(C, M) ~ 1,
  data=dat,
  family=lp_hyper_smooth,
  stanvars=stanvars,
  iter=4000,
  warmup=2000, 
  init=0,
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.3.34.2)’
    ## using SDK: ‘MacOSX27.0.sdk’
    ## clang -arch arm64 -I"/Library/Frameworks/R.framework/Resources/include" -DNDEBUG   -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/Rcpp/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppEigen/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppEigen/include/unsupported"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/BH/include" -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/src/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppParallel/include/" -DRCPP_PARALLEL_USE_TBB=1 -DTBB_INTERFACE_NEW -I/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppParallel/include -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/rstan/include" -DEIGEN_NO_DEBUG  -DBOOST_DISABLE_ASSERTS  -DBOOST_PENDING_INTEGER_LOG2_HPP  -DSTAN_THREADS  -DUSE_STANC3 -DSTRICT_R_HEADERS  -DBOOST_PHOENIX_NO_VARIADIC_EXPRESSION  -D_HAS_AUTO_PTR_ETC=0  -include '/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/stan/math/prim/fun/Eigen.hpp'  -D_REENTRANT -DRCPP_PARALLEL_USE_TBB=1   -I/opt/R/arm64/include    -fPIC  -falign-functions=64 -Wall -g -O2  -c foo.c -o foo.o
    ## In file included from <built-in>:1:
    ## /Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/stan/math/prim/fun/Eigen.hpp:3:10: fatal error: 'stdexcept' file not found
    ##     3 | #include <stdexcept>
    ##       |          ^~~~~~~~~~~
    ## 1 error generated.
    ## make: *** [foo.o] Error 1

    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 1).
    ## Chain 1: 
    ## Chain 1: Gradient evaluation took 1.5e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.15 seconds.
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
    ## Chain 1:  Elapsed Time: 0.031 seconds (Warm-up)
    ## Chain 1:                0.039 seconds (Sampling)
    ## Chain 1:                0.07 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.032 seconds (Warm-up)
    ## Chain 2:                0.047 seconds (Sampling)
    ## Chain 2:                0.079 seconds (Total)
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
    ## Chain 3:                0.027 seconds (Sampling)
    ## Chain 3:                0.059 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 2e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.02 seconds.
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
    ## Chain 4:  Elapsed Time: 0.032 seconds (Warm-up)
    ## Chain 4:                0.036 seconds (Sampling)
    ## Chain 4:                0.068 seconds (Total)
    ## Chain 4:

``` r
fit
```

    ##  Family: lp_hyper_smooth 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 4000; warmup = 2000; thin = 1;
    ##          total post-warmup draws = 8000
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.51      0.05     6.41     6.61 1.00     1863     1713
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
  family=lp_hyper_smooth,
  stanvars=stanvars,
  prior=c(prior(exponential(3), class="sd")),
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.3.34.2)’
    ## using SDK: ‘MacOSX27.0.sdk’
    ## clang -arch arm64 -I"/Library/Frameworks/R.framework/Resources/include" -DNDEBUG   -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/Rcpp/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppEigen/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppEigen/include/unsupported"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/BH/include" -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/src/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppParallel/include/" -DRCPP_PARALLEL_USE_TBB=1 -DTBB_INTERFACE_NEW -I/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppParallel/include -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/rstan/include" -DEIGEN_NO_DEBUG  -DBOOST_DISABLE_ASSERTS  -DBOOST_PENDING_INTEGER_LOG2_HPP  -DSTAN_THREADS  -DUSE_STANC3 -DSTRICT_R_HEADERS  -DBOOST_PHOENIX_NO_VARIADIC_EXPRESSION  -D_HAS_AUTO_PTR_ETC=0  -include '/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/stan/math/prim/fun/Eigen.hpp'  -D_REENTRANT -DRCPP_PARALLEL_USE_TBB=1   -I/opt/R/arm64/include    -fPIC  -falign-functions=64 -Wall -g -O2  -c foo.c -o foo.o
    ## In file included from <built-in>:1:
    ## /Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/stan/math/prim/fun/Eigen.hpp:3:10: fatal error: 'stdexcept' file not found
    ##     3 | #include <stdexcept>
    ##       |          ^~~~~~~~~~~
    ## 1 error generated.
    ## make: *** [foo.o] Error 1

    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 1).
    ## Chain 1: 
    ## Chain 1: Gradient evaluation took 3.5e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.35 seconds.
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
    ## Chain 1:  Elapsed Time: 0.127 seconds (Warm-up)
    ## Chain 1:                0.149 seconds (Sampling)
    ## Chain 1:                0.276 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 4e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.04 seconds.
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
    ## Chain 2:  Elapsed Time: 0.121 seconds (Warm-up)
    ## Chain 2:                0.087 seconds (Sampling)
    ## Chain 2:                0.208 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.181 seconds (Warm-up)
    ## Chain 3:                0.087 seconds (Sampling)
    ## Chain 3:                0.268 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 4e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.04 seconds.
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
    ## Chain 4:  Elapsed Time: 0.154 seconds (Warm-up)
    ## Chain 4:                0.081 seconds (Sampling)
    ## Chain 4:                0.235 seconds (Total)
    ## Chain 4:

``` r
fit_re
```

    ##  Family: lp_hyper_smooth 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 + (1 | BY) 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 2000; warmup = 1000; thin = 1;
    ##          total post-warmup draws = 4000
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     0.29      0.11     0.11     0.53 1.00     1229     1674
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.49      0.10     6.30     6.68 1.00     1778     1700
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
  family=lp_hyper_smooth,
  stanvars=stanvars,
  prior=c(
    prior(exponential(3), class="sd"),
    prior(exponential(3), class="sds")),
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.3.34.2)’
    ## using SDK: ‘MacOSX27.0.sdk’
    ## clang -arch arm64 -I"/Library/Frameworks/R.framework/Resources/include" -DNDEBUG   -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/Rcpp/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppEigen/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppEigen/include/unsupported"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/BH/include" -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/src/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/"  -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppParallel/include/" -DRCPP_PARALLEL_USE_TBB=1 -DTBB_INTERFACE_NEW -I/Library/Frameworks/R.framework/Versions/4.6/Resources/library/RcppParallel/include -I"/Library/Frameworks/R.framework/Versions/4.6/Resources/library/rstan/include" -DEIGEN_NO_DEBUG  -DBOOST_DISABLE_ASSERTS  -DBOOST_PENDING_INTEGER_LOG2_HPP  -DSTAN_THREADS  -DUSE_STANC3 -DSTRICT_R_HEADERS  -DBOOST_PHOENIX_NO_VARIADIC_EXPRESSION  -D_HAS_AUTO_PTR_ETC=0  -include '/Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/stan/math/prim/fun/Eigen.hpp'  -D_REENTRANT -DRCPP_PARALLEL_USE_TBB=1   -I/opt/R/arm64/include    -fPIC  -falign-functions=64 -Wall -g -O2  -c foo.c -o foo.o
    ## In file included from <built-in>:1:
    ## /Library/Frameworks/R.framework/Versions/4.6/Resources/library/StanHeaders/include/stan/math/prim/fun/Eigen.hpp:3:10: fatal error: 'stdexcept' file not found
    ##     3 | #include <stdexcept>
    ##       |          ^~~~~~~~~~~
    ## 1 error generated.
    ## make: *** [foo.o] Error 1

    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 1).
    ## Chain 1: 
    ## Chain 1: Gradient evaluation took 3.9e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.39 seconds.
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
    ## Chain 1:  Elapsed Time: 0.273 seconds (Warm-up)
    ## Chain 1:                0.127 seconds (Sampling)
    ## Chain 1:                0.4 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.234 seconds (Warm-up)
    ## Chain 2:                0.201 seconds (Sampling)
    ## Chain 2:                0.435 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.246 seconds (Warm-up)
    ## Chain 3:                0.42 seconds (Sampling)
    ## Chain 3:                0.666 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.22 seconds (Warm-up)
    ## Chain 4:                0.179 seconds (Sampling)
    ## Chain 4:                0.399 seconds (Total)
    ## Chain 4:

``` r
fit_spline
```

    ##  Family: lp_hyper_smooth 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 + s(Year, k = 4) + (1 | BY) 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 2000; warmup = 1000; thin = 1;
    ##          total post-warmup draws = 4000
    ## 
    ## Smoothing Spline Hyperparameters:
    ##              Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sds(sYear_1)     0.42      0.37     0.01     1.36 1.00     1966     1971
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     0.26      0.12     0.05     0.52 1.00     1061     1185
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.26     6.67 1.00     1722     1352
    ## sYear_1       0.50      0.86    -1.32     2.17 1.00     1958     2233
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
    ## 1  2008          521     1193    1126     1266
    ## 2  2009          767     1439    1372     1512
    ## 3  2010          367     1039     972     1112
    ## 4  2011          908     1580    1513     1653
    ## 5  2012          941     1613    1546     1686
    ## 6  2013          530     1202    1135     1275
    ## 7  2014          165      837     770      910
    ## 8  2015          115      787     720      860
    ## 9  2016          388     1060     993     1133
    ## 10 2017          441     1113    1046     1186
    ## 11 2018          379     1051     984     1124
    ## 12 2019          416     1088    1021     1161
    ## 13 2020          645     1317    1250     1390
    ## 14 2021          629     1301    1234     1374
    ## 15 2022          692     1364    1297     1437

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
    ## 1  2008          521     1421    1147     2007
    ## 2  2009          767     1300    1154     1478
    ## 3  2010          367      944     736     1234
    ## 4  2011          908     1615    1430     1890
    ## 5  2012          941     1730    1541     1994
    ## 6  2013          530     1048     921     1209
    ## 7  2014          165      624     420      895
    ## 8  2015          115      638     395      949
    ## 9  2016          388     1066     849     1389
    ## 10 2017          441     1087     915     1307
    ## 11 2018          379     1103     874     1488
    ## 12 2019          416     1004     822     1245
    ## 13 2020          645     1378    1155     1768
    ## 14 2021          629     1460    1232     1825
    ## 15 2022          692     1503    1327     1742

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
    ## 1  2008          521     1372    1074     1948
    ## 2  2009          767     1295    1146     1481
    ## 3  2010          367      929     734     1190
    ## 4  2011          908     1582    1407     1849
    ## 5  2012          941     1699    1501     1969
    ## 6  2013          530     1042     913     1206
    ## 7  2014          165      620     423      863
    ## 8  2015          115      640     404      921
    ## 9  2016          388     1049     842     1391
    ## 10 2017          441     1088     919     1304
    ## 11 2018          379     1104     879     1487
    ## 12 2019          416     1035     841     1287
    ## 13 2020          645     1415    1164     1813
    ## 14 2021          629     1500    1263     1895
    ## 15 2022          692     1538    1353     1794

``` r
# Pointwise log-likelihood function required by brms::loo()
log_lik_lp_hyper_smooth <- function(i, prep) {
  mu <- brms::get_dpar(prep, "mu", i=i)
  R <- prep$data$Y[i]
  C <- prep$data$vint1[i]
  M <- prep$data$vint2[i]
  U <- C - R + M
  N <- U + mu
  log_choose_M_R <- lchoose(M, R)
  log_choose_NM_CR <- lgamma(N - M + 1) - lgamma(C - R + 1) - lgamma(N - M - C + R + 1)
  log_choose_N_C <- lgamma(N + 1) - lgamma(C + 1) - lgamma(N - C + 1)
  return(log_choose_M_R + log_choose_NM_CR - log_choose_N_C)}

# compute LOO-CV for each model
fit <- add_criterion(fit, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)
  
fit_re <- add_criterion(fit_re, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

fit_spline <- add_criterion(fit_spline, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

# compare predictive accuracy
loo_compare(fit, fit_re, fit_spline, criterion="loo")
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_re       0.0     0.0      NA                    
    ##  fit_spline      -1.3     1.5    0.81   N < 100          
    ##         fit      -5.2     2.7    0.97   N < 100

``` r
loo_compare(fit, fit_re, fit_spline, criterion="waic")
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_re       0.0     0.0      NA                    
    ##  fit_spline      -0.9     1.2    0.78   N < 100          
    ##         fit      -7.0     2.9    0.99   N < 100

``` r
# 
plot_df_re <- 
  mutate(
    dat,
    observed_min=U_vec,
    chapman_est=((M + 1) * (C + 1) / (R + 1)) - 1,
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

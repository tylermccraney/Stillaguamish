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

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.4.1.1)’
    ## using SDK: ‘MacOSX27.2.sdk’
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
    ## Chain 1: Gradient evaluation took 1.7e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.17 seconds.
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
    ## Chain 1:                0.026 seconds (Sampling)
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
    ## Chain 2:  Elapsed Time: 0.031 seconds (Warm-up)
    ## Chain 2:                0.041 seconds (Sampling)
    ## Chain 2:                0.072 seconds (Total)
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
    ## Chain 3:                0.039 seconds (Sampling)
    ## Chain 3:                0.071 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.031 seconds (Warm-up)
    ## Chain 4:                0.028 seconds (Sampling)
    ## Chain 4:                0.059 seconds (Total)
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
    ## Intercept     6.51      0.05     6.40     6.61 1.00     2482     1868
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

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.4.1.1)’
    ## using SDK: ‘MacOSX27.2.sdk’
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
    ## Chain 1: Gradient evaluation took 3.4e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.34 seconds.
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
    ## Chain 1:  Elapsed Time: 0.164 seconds (Warm-up)
    ## Chain 1:                0.097 seconds (Sampling)
    ## Chain 1:                0.261 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.148 seconds (Warm-up)
    ## Chain 2:                0.113 seconds (Sampling)
    ## Chain 2:                0.261 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.15 seconds (Warm-up)
    ## Chain 3:                0.16 seconds (Sampling)
    ## Chain 3:                0.31 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.125 seconds (Warm-up)
    ## Chain 4:                0.101 seconds (Sampling)
    ## Chain 4:                0.226 seconds (Total)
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
    ## sd(Intercept)     0.28      0.10     0.10     0.50 1.00     1387     1366
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.28     6.66 1.00     1511     1945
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

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.4.1.1)’
    ## using SDK: ‘MacOSX27.2.sdk’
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
    ## Chain 1: Gradient evaluation took 4e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.4 seconds.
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
    ## Chain 1:  Elapsed Time: 0.263 seconds (Warm-up)
    ## Chain 1:                0.319 seconds (Sampling)
    ## Chain 1:                0.582 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.257 seconds (Warm-up)
    ## Chain 2:                0.174 seconds (Sampling)
    ## Chain 2:                0.431 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.197 seconds (Warm-up)
    ## Chain 3:                0.182 seconds (Sampling)
    ## Chain 3:                0.379 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 7e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.07 seconds.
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
    ## Chain 4:  Elapsed Time: 0.289 seconds (Warm-up)
    ## Chain 4:                0.197 seconds (Sampling)
    ## Chain 4:                0.486 seconds (Total)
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
    ## sds(sYear_1)     0.42      0.38     0.01     1.36 1.00     1780     1757
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     0.27      0.12     0.06     0.53 1.00     1157     1372
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.27     6.67 1.00     1479     1504
    ## sYear_1       0.44      0.88    -1.44     2.13 1.00     1766     2079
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
    ## 1  2008          521     1192    1125     1261
    ## 2  2009          767     1438    1371     1507
    ## 3  2010          367     1038     971     1107
    ## 4  2011          908     1579    1512     1648
    ## 5  2012          941     1612    1545     1681
    ## 6  2013          530     1201    1134     1270
    ## 7  2014          165      836     769      905
    ## 8  2015          115      786     719      855
    ## 9  2016          388     1059     992     1128
    ## 10 2017          441     1112    1045     1181
    ## 11 2018          379     1050     983     1119
    ## 12 2019          416     1087    1020     1156
    ## 13 2020          645     1316    1249     1385
    ## 14 2021          629     1300    1233     1369
    ## 15 2022          692     1363    1296     1432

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
    ## 1  2008          521     1421    1143     1958
    ## 2  2009          767     1297    1148     1473
    ## 3  2010          367      949     738     1216
    ## 4  2011          908     1610    1420     1879
    ## 5  2012          941     1731    1543     2010
    ## 6  2013          530     1050     914     1217
    ## 7  2014          165      622     427      890
    ## 8  2015          115      640     404      949
    ## 9  2016          388     1065     839     1413
    ## 10 2017          441     1086     926     1305
    ## 11 2018          379     1100     876     1469
    ## 12 2019          416     1009     826     1233
    ## 13 2020          645     1377    1152     1767
    ## 14 2021          629     1460    1231     1833
    ## 15 2022          692     1501    1322     1752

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
    ## 1  2008          521     1384    1080     1975
    ## 2  2009          767     1290    1147     1480
    ## 3  2010          367      928     728     1184
    ## 4  2011          908     1590    1408     1864
    ## 5  2012          941     1702    1506     1979
    ## 6  2013          530     1043     916     1197
    ## 7  2014          165      618     421      861
    ## 8  2015          115      630     402      907
    ## 9  2016          388     1047     833     1381
    ## 10 2017          441     1088     926     1303
    ## 11 2018          379     1105     867     1468
    ## 12 2019          416     1031     837     1274
    ## 13 2020          645     1420    1171     1813
    ## 14 2021          629     1499    1264     1873
    ## 15 2022          692     1538    1345     1789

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
    ##  fit_spline      -0.8     1.8    0.68   N < 100          
    ##         fit      -4.8     2.7    0.96   N < 100

``` r
loo_compare(fit, fit_re, fit_spline, criterion="waic")
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_re       0.0     0.0      NA                    
    ##  fit_spline      -0.3     1.2    0.61   N < 100          
    ##         fit      -6.8     2.9    0.99   N < 100

``` r
# 
plot_df_re <- 
  mutate(
    dat,
    observed_min=U_vec,
    chapman_est=((M+1)*(C+1)/(R+1))-1,
    N_mean=apply(N_total_draws_re, 2, mean),
    N_low95=apply(N_total_draws_re, 2, quantile, 0.025),
    N_high95=apply(N_total_draws_re, 2, quantile, 0.975))

ggplot(plot_df_re, aes(x=BY)) +
  geom_col(aes(y=N_redd, color="Redd-Based Estimate"), fill="grey85", width=0.5) +
  geom_pointrange(aes(y=N_mean, ymin=N_low95, ymax=N_high95, color="Posterior Mean w/ 95% CI"), shape=21, fill="white") +
  geom_point(aes(y=chapman_est, shape="Chapman Point Estimate"), color="black", size=2.5, stroke=1) +
  scale_fill_manual(name=NULL, values=c("Posterior Mean w/ 95% CI"="#2b8cbe", "Redd-Based Estimate"="grey85"), aesthetics=c("colour", "fill")) +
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

``` r
plot_df_cand <- 
  left_join(x=select(plot_df_re, BY, M, C, R, N_redd, chapman_est), y=rename(summary_re, BY=year), by=join_by(BY)) |>
  left_join(y=rename(summary_spline, BY=year) |> select(-observed_min), by=join_by(BY), suffix=c("_re", "_spline")) |>
  left_join(y=rename(summary_null, BY=year, N_median_null=N_median, N_low95_null=N_low95, N_high95_null=N_high95) |> select(-observed_min), by=join_by(BY))

ggplot(plot_df_cand) +
  geom_col(aes(x=BY, y=N_redd, color="Redd-Based", fill="Redd-Based"), width=0.5) +
  geom_pointrange(aes(x=BY+0.125, y=N_median_re, ymin=N_low95_re, ymax=N_high95_re, color="Partial Pooling"), shape=21, fill="white") +
  geom_pointrange(aes(x=BY-0.125, y=N_median_null, ymin=N_low95_null, ymax=N_high95_null, color="No Pooling"), shape=22, fill="white") +
  geom_point(aes(x=BY, y=chapman_est, shape="Chapman MLE"), color="black", size=2.5, stroke=1) +
  scale_colour_manual(name=NULL, values=c("Partial Pooling"="#2b8cbe", "No Pooling"="#9b8cbe", "Redd-Based"="grey85"), aesthetics=c("colour", "fill")) +
  scale_shape_manual(name=NULL, values=c("Chapman MLE"=4)) +
  labs(
    title="Hypergeometric Lincoln-Petersen CKMR",
    subtitle=expression("Posterior Median " %+-% "95% Credible Interval"),
    x=NULL,
    y="Escapement (N)") +
  theme_minimal(base_size=13) +
  theme(
    legend.position="bottom",
    panel.grid.major.x=element_blank(), 
    panel.grid.minor.x=element_blank())
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-5.png)<!-- -->

Let *N* be the total spawning population (adults that survived to the
spawning grounds, which is what *C* and carcasses directly sample), and
let *s* ∈ (0, 1) be the pre-spawn survival probability of migrating
adults: - $M_{c}$: Number of genotyped carcasses (100% survived to
spawn). - $R_{c}$: Unique parent assignments matched to genotyped
carcasses. - $M_{m}$: Number of genotyped migrating adults sampled en
route. - $R_{m}$: Unique parent assignments matched to migrating
adults. - $C$: Total unique parents inferred from the offspring sample.

``` r
cm <- 
  mutate(dat, Mc=M, Mm=abs(M+round(rnorm(1, sd=20))), Rc=R, Rm=abs(R+round(rnorm(1, sd=5)))) |> 
  select(-M, -G, -R, -N_hyp, -N_hyp_CV, -N_redd)

cm
```

    ##      BY   C Year Time  Mc  Mm Rc Rm
    ## 1  2008 468   -7    1  72  70 19 20
    ## 2  2009 703   -6    2 147 145 83 84
    ## 3  2010 334   -5    3  54  52 21 22
    ## 4  2011 854   -4    4 112 110 58 59
    ## 5  2012 855   -3    5 164 162 78 79
    ## 6  2013 404   -2    6 211 209 85 86
    ## 7  2014 121   -1    7  61  59 17 18
    ## 8  2015  75    0    8  49  47  9 10
    ## 9  2016 345    1    9  63  61 20 21
    ## 10 2017 301    2   10 194 192 54 55
    ## 11 2018 333    3   11  64  62 18 19
    ## 12 2019 357    4   12  94  92 35 36
    ## 13 2020 611    5   13  58  56 24 25
    ## 14 2021 560    6   14 106 104 37 38
    ## 15 2022 502    7   15 280 278 90 91

``` r
lp_hyp_dropout <- custom_family(
  name="lp_hyp_dropout",
  dpars=c("mu", "s"),
  links=c("log", "logit"),
  type="int",
  vars=c("vint1[n]", "vint2[n]", "vint3[n]", "vint4[n]"))

stan_hyp_dropout <- "
  // continuous hypergeometric log-PMF
  real hyper_cont_lpmf(int R, real N_tot, int C_mark, int M_draw) {
    real log_choose_M_R = lchoose(M_draw, R);
    real log_choose_NM_CR = lgamma(N_tot - M_draw + 1) - lgamma(C_mark - R + 1) - lgamma(N_tot - M_draw - C_mark + R + 1);
    real log_choose_N_C = lgamma(N_tot + 1) - lgamma(C_mark + 1) - lgamma(N_tot - C_mark + 1);
    return log_choose_M_R + log_choose_NM_CR - log_choose_N_C;
  }
  real lp_hyp_dropout_lpmf(int Rc, real mu, real s, int C, int Mc, int Rm, int Mm) {
    // minimum known unique spawners (from carcasses + all unique parents)
    real U_spawn = C - Rc + Mc;
    // total spawner abundance N
    real N = U_spawn + mu;
    // likelihood for carcasses (all reached spawning grounds)
    real lp_carcass = hyper_cont_lpmf(Rc | N, C, Mc);
    // likelihood for migrating adults (dropout survival, s)
    // N spawners: N_run = N / s, N_run >= C - Rm + Mm
    real N_run = fmax(N / s, (C - Rm + Mm) + 1e-6);
    real lp_mig = hyper_cont_lpmf(Rm | N_run, C, Mm);
    return lp_carcass + lp_mig;
  }
"

stanvars_dropout <- stanvar(scode=stan_hyp_dropout, block="functions")

fit_dropout <- brm(
  formula=bf(
    Rc|vint(C, Mc, Rm, Mm) ~ 1,
    s ~ 1),
  data=cm,
  family=lp_hyp_dropout,
  stanvars=stanvars_dropout,
  prior=c(prior(normal(0, 1.5), class="Intercept", dpar="s")), # weakly inform. prior on survival
  iter=4000,
  warmup=2000,
  init=0,
  save_pars=save_pars(all=TRUE),
  control=list(adapt_delta=0.99))
```

    ## Running /Library/Frameworks/R.framework/Resources/bin/R CMD SHLIB foo.c
    ## using C compiler: ‘Apple clang version 21.0.0 (clang-2100.4.1.1)’
    ## using SDK: ‘MacOSX27.2.sdk’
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
    ## Chain 1: Gradient evaluation took 2.9e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.29 seconds.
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
    ## Chain 1:  Elapsed Time: 0.124 seconds (Warm-up)
    ## Chain 1:                0.1 seconds (Sampling)
    ## Chain 1:                0.224 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 6e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.06 seconds.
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
    ## Chain 2:  Elapsed Time: 0.129 seconds (Warm-up)
    ## Chain 2:                0.169 seconds (Sampling)
    ## Chain 2:                0.298 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 6e-06 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.06 seconds.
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
    ## Chain 3:  Elapsed Time: 0.112 seconds (Warm-up)
    ## Chain 3:                0.102 seconds (Sampling)
    ## Chain 3:                0.214 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 6e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.06 seconds.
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
    ## Chain 4:  Elapsed Time: 0.123 seconds (Warm-up)
    ## Chain 4:                0.089 seconds (Sampling)
    ## Chain 4:                0.212 seconds (Total)
    ## Chain 4:

``` r
fit_dropout
```

    ##  Family: lp_hyp_dropout 
    ##   Links: mu = log; s = logit 
    ## Formula: Rc | vint(C, Mc, Rm, Mm) ~ 1 
    ##          s ~ 1
    ##    Data: cm (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 4000; warmup = 2000; thin = 1;
    ##          total post-warmup draws = 8000
    ## 
    ## Regression Coefficients:
    ##             Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept       6.43      0.04     6.35     6.52 1.00     2889     3374
    ## s_Intercept     3.40      0.65     2.39     4.87 1.00     2756     2578
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_dropout)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

``` r
log_lik_lp_hyp_dropout <- function(i, prep){
  mu <- brms::get_dpar(prep, "mu", i=i)
  s <- brms::get_dpar(prep, "s",  i=i)
  Rc <- prep$data$Y[i]
  C <- prep$data$vint1[i]
  Mc <- prep$data$vint2[i]
  Rm <- prep$data$vint3[i]
  Mm <- prep$data$vint4[i]
  hyper_cont_lpmf <- function(R, N_tot, C_mark, M_draw) {
    log_choose_M_R <- lchoose(M_draw, R)
    log_choose_NM_CR <- lgamma(N_tot-M_draw+1)-lgamma(C_mark-R+1)-lgamma(N_tot-M_draw-C_mark+R+1)
    log_choose_N_C <- lgamma(N_tot+1)-lgamma(C_mark+1)-lgamma(N_tot-C_mark+1)
    log_choose_M_R+log_choose_NM_CR-log_choose_N_C}
  U_spawn <- C-Rc+Mc
  N <- U_spawn+mu
  N_run <- pmax(N/s, (C-Rm+Mm)+1e-6)
  lp_carcass <- hyper_cont_lpmf(Rc, N, C, Mc)
  lp_mig <- hyper_cont_lpmf(Rm, N_run, C, Mm)
  return(lp_carcass+lp_mig)}


posterior_epred_lp_hyp_dropout <- function(prep){
  # If user requests a specific dpar (e.g., dpar="s" or dpar="mu"), return it directly
  dpar <- prep$dpar
  if (!is.null(dpar)){return(brms::get_dpar(prep, dpar))}
  # Otherwise, return expected value of the response E[Rc]=Mc * (C / N)
  mu <- brms::get_dpar(prep, "mu") # matrix: draws x observations
  Rc <- prep$data$Y
  C <- prep$data$vint1
  Mc <- prep$data$vint2
  U_spawn <- C-Rc+Mc
  N <- sweep(mu, 2, U_spawn, "+")
  # Expected carcass matches across draws and observations
  E_Rc <- sweep(1/N, 2, Mc*C, "*")
  return(E_Rc)}


posterior_predict_lp_hyp_dropout <- function(i, prep, ...){
  mu <- brms::get_dpar(prep, "mu", i=i)
  Rc <- prep$data$Y[i]
  C <- prep$data$vint1[i]
  Mc <- prep$data$vint2[i]
  U_spawn <- C-Rc+Mc
  N <- round(U_spawn+mu)
  rhyper(nn=length(mu), m=C, n=N-C, k=Mc)}
```

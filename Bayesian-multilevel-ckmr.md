Hierarchical Bayesian Models for Close-Kin Mark-Recapture
================
Tyler McCraney

``` r
library(tidyverse)
library(brms)

# import Data (2008-2022)
dat <- 
  read.table(
    "~/Google Drive/My Drive/Stillaguamish/BayesianCKMR/Smith_et_al_2024_tab3.txt", 
    header=TRUE)

# center for numerical stability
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
# define smooth Hypergeometric family (mu = unobserved individuals > 0)
lp_hyp <- custom_family(
  name="lp_hyp",
  dpars="mu",
  links="log",
  type="int",
  vars=c("vint1[n]", "vint2[n]")
)

stan_hyp <- "
  real lp_hyp_lpmf(int R, real mu, int C, int M) {
    // total population N = observed unique individuals + unobserved (mu)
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
  formula=bf(
    R | vint(C, M) ~ 1
    ),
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
    ## Chain 1:                0.034 seconds (Sampling)
    ## Chain 1:                0.065 seconds (Total)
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
    ## Chain 2:                0.035 seconds (Sampling)
    ## Chain 2:                0.066 seconds (Total)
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
    ## Chain 3:                0.036 seconds (Sampling)
    ## Chain 3:                0.068 seconds (Total)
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
    ## Chain 4:                0.037 seconds (Sampling)
    ## Chain 4:                0.07 seconds (Total)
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
    ## Intercept     6.51      0.05     6.41     6.61 1.00     2096     2229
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
  formula=bf(
    R | vint(C, M) ~ 1 + (1 | BY)
    ),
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
    ## Chain 1: Gradient evaluation took 3.1e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.31 seconds.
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
    ## Chain 1:  Elapsed Time: 0.128 seconds (Warm-up)
    ## Chain 1:                0.098 seconds (Sampling)
    ## Chain 1:                0.226 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.156 seconds (Warm-up)
    ## Chain 2:                0.099 seconds (Sampling)
    ## Chain 2:                0.255 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.128 seconds (Warm-up)
    ## Chain 3:                0.092 seconds (Sampling)
    ## Chain 3:                0.22 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.165 seconds (Warm-up)
    ## Chain 4:                0.073 seconds (Sampling)
    ## Chain 4:                0.238 seconds (Total)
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
    ## sd(Intercept)     0.29      0.10     0.11     0.52 1.00     1155     1665
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.27     6.68 1.00     1413     1489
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
  formula=bf(
    R | vint(C, M) ~ 1 + s(Year, k=4) + (1 | BY)
    ),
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
    ## Chain 1:  Elapsed Time: 0.21 seconds (Warm-up)
    ## Chain 1:                0.148 seconds (Sampling)
    ## Chain 1:                0.358 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.263 seconds (Warm-up)
    ## Chain 2:                0.204 seconds (Sampling)
    ## Chain 2:                0.467 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.207 seconds (Warm-up)
    ## Chain 3:                0.119 seconds (Sampling)
    ## Chain 3:                0.326 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.282 seconds (Warm-up)
    ## Chain 4:                0.227 seconds (Sampling)
    ## Chain 4:                0.509 seconds (Total)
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
    ## sds(sYear_1)     0.42      0.39     0.01     1.42 1.00     1830     2013
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     0.26      0.11     0.05     0.51 1.00      953      752
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.27     6.67 1.00     1851     1530
    ## sYear_1       0.48      0.87    -1.39     2.14 1.00     1639     1638
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_spline)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-3.png)<!-- -->

``` r
# recover total population draws: N_t = U_t + N_unobs_t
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
    ## 1  2008          521     1191    1127     1266
    ## 2  2009          767     1437    1373     1512
    ## 3  2010          367     1037     973     1112
    ## 4  2011          908     1578    1514     1653
    ## 5  2012          941     1611    1547     1686
    ## 6  2013          530     1200    1136     1275
    ## 7  2014          165      835     771      910
    ## 8  2015          115      785     721      860
    ## 9  2016          388     1058     994     1133
    ## 10 2017          441     1111    1047     1186
    ## 11 2018          379     1049     985     1124
    ## 12 2019          416     1086    1022     1161
    ## 13 2020          645     1315    1251     1390
    ## 14 2021          629     1299    1235     1374
    ## 15 2022          692     1362    1298     1437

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
    ## 1  2008          521     1420    1150     1961
    ## 2  2009          767     1296    1146     1476
    ## 3  2010          367      943     741     1215
    ## 4  2011          908     1616    1424     1885
    ## 5  2012          941     1730    1536     2005
    ## 6  2013          530     1049     918     1213
    ## 7  2014          165      624     429      868
    ## 8  2015          115      638     389      935
    ## 9  2016          388     1064     840     1415
    ## 10 2017          441     1084     919     1301
    ## 11 2018          379     1099     865     1493
    ## 12 2019          416     1007     819     1235
    ## 13 2020          645     1379    1156     1741
    ## 14 2021          629     1458    1231     1816
    ## 15 2022          692     1503    1322     1753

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
    ## 1  2008          521     1376    1081     1936
    ## 2  2009          767     1291    1141     1480
    ## 3  2010          367      932     727     1198
    ## 4  2011          908     1582    1407     1863
    ## 5  2012          941     1696    1512     1966
    ## 6  2013          530     1043     908     1203
    ## 7  2014          165      621     413      859
    ## 8  2015          115      637     397      909
    ## 9  2016          388     1050     841     1395
    ## 10 2017          441     1084     922     1303
    ## 11 2018          379     1108     882     1509
    ## 12 2019          416     1030     836     1273
    ## 13 2020          645     1417    1180     1799
    ## 14 2021          629     1500    1263     1887
    ## 15 2022          692     1543    1345     1782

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

# pointwise log-likelihood function required by brms::loo()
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
    ##  fit_spline      -1.0     1.6    0.73   N < 100          
    ##         fit      -5.2     2.7    0.97   N < 100

``` r
loo_compare(fit, fit_re, fit_spline, criterion="waic")
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_re       0.0     0.0      NA                    
    ##  fit_spline      -0.6     1.1    0.71   N < 100          
    ##         fit      -7.1     3.0    0.99   N < 100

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
    title="Hierarchical Bayesian Hypergeometric Lincoln-Petersen CKMR",
    subtitle=expression("Posterior Median "%+-%~"95% Credible Interval"),
    x=NULL,
    y="Escapement (N)") +
  theme_minimal(base_size=13) +
  theme(
    legend.position="bottom",
    panel.grid.major.x=element_blank(), 
    panel.grid.minor.x=element_blank())
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-5.png)<!-- -->

### Extending model to incorporate migrating adults while accounting for pre-spawn mortality and(or) spawning grounds not surveyed for carcasses (dropout).

Let *N* be the total spawning population (adults that survived to the
spawning grounds, which is what *C* and carcasses directly sample), and
let *s* ∈ (0, 1) be the pre-spawn survival probability of migrating
adults:\
- $M_c$: Number of genotyped carcasses (100% survived to spawn).\
- $R_c$: Unique parent assignments matched to genotyped carcasses.\
- $M_m$: Number of genotyped migrating adults sampled en route.\
- $R_m$: Unique parent assignments matched to migrating adults.\
- $C$: Total unique parents inferred from the offspring sample.

``` r
cm <- 
  mutate(dat, Mc=M, Mm=abs(M+round(rnorm(1, sd=20))), Rc=R, Rm=abs(R+round(rnorm(1, sd=5)))) |> 
  select(-M, -G, -R, -N_hyp, -N_hyp_CV, -N_redd)

cm
```

    ##      BY   C Year Time  Mc  Mm Rc Rm
    ## 1  2008 468   -7    1  72  74 19 18
    ## 2  2009 703   -6    2 147 149 83 82
    ## 3  2010 334   -5    3  54  56 21 20
    ## 4  2011 854   -4    4 112 114 58 57
    ## 5  2012 855   -3    5 164 166 78 77
    ## 6  2013 404   -2    6 211 213 85 84
    ## 7  2014 121   -1    7  61  63 17 16
    ## 8  2015  75    0    8  49  51  9  8
    ## 9  2016 345    1    9  63  65 20 19
    ## 10 2017 301    2   10 194 196 54 53
    ## 11 2018 333    3   11  64  66 18 17
    ## 12 2019 357    4   12  94  96 35 34
    ## 13 2020 611    5   13  58  60 24 23
    ## 14 2021 560    6   14 106 108 37 36
    ## 15 2022 502    7   15 280 282 90 89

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

# fit intercept-only model
fit_dropout <- brm(
  formula=bf(
    Rc | vint(C, Mc, Rm, Mm) ~ 1,
    s ~ 1
    ),
  data=cm,
  family=lp_hyp_dropout,
  stanvars=stanvars_dropout,
  prior=c(prior(normal(0, 1), class="Intercept", dpar="s")), # weakly inform. prior on survival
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
    ## Chain 1: Gradient evaluation took 3.6e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.36 seconds.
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
    ## Chain 1:  Elapsed Time: 0.129 seconds (Warm-up)
    ## Chain 1:                0.15 seconds (Sampling)
    ## Chain 1:                0.279 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 7e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.07 seconds.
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
    ## Chain 2:  Elapsed Time: 0.121 seconds (Warm-up)
    ## Chain 2:                0.137 seconds (Sampling)
    ## Chain 2:                0.258 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.129 seconds (Warm-up)
    ## Chain 3:                0.127 seconds (Sampling)
    ## Chain 3:                0.256 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.127 seconds (Warm-up)
    ## Chain 4:                0.103 seconds (Sampling)
    ## Chain 4:                0.23 seconds (Total)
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
    ## Intercept       6.46      0.05     6.36     6.55 1.00     2459     2896
    ## s_Intercept     2.38      0.39     1.76     3.27 1.00     2441     2182
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_dropout)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

``` r
# fit random intercept model
# partial pooling of variance for N and s
fit_dropout_re <- brm(
  formula=bf(
    Rc | vint(C, Mc, Rm, Mm) ~ 1 + (1 | BY),
    s ~ 1 + (1 | BY)
    ),
  data=cm,
  family=lp_hyp_dropout,
  stanvars=stanvars_dropout,
  prior=c(
    prior(exponential(3), class="sd", dpar="mu"),
    prior(normal(0, 1), class="Intercept", dpar="s"), # weakly informative prior on s
    prior(exponential(3), class="sd", dpar="s")),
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
    ## Chain 1: Gradient evaluation took 4.7e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.47 seconds.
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
    ## Chain 1:  Elapsed Time: 0.603 seconds (Warm-up)
    ## Chain 1:                0.374 seconds (Sampling)
    ## Chain 1:                0.977 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 9e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.09 seconds.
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
    ## Chain 2:  Elapsed Time: 0.559 seconds (Warm-up)
    ## Chain 2:                0.381 seconds (Sampling)
    ## Chain 2:                0.94 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 8e-06 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.08 seconds.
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
    ## Chain 3:  Elapsed Time: 0.636 seconds (Warm-up)
    ## Chain 3:                0.501 seconds (Sampling)
    ## Chain 3:                1.137 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 8e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.08 seconds.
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
    ## Chain 4:  Elapsed Time: 0.612 seconds (Warm-up)
    ## Chain 4:                0.473 seconds (Sampling)
    ## Chain 4:                1.085 seconds (Total)
    ## Chain 4:

``` r
fit_dropout_re
```

    ##  Family: lp_hyp_dropout 
    ##   Links: mu = log; s = logit 
    ## Formula: Rc | vint(C, Mc, Rm, Mm) ~ 1 + (1 | BY) 
    ##          s ~ 1 + (1 | BY)
    ##    Data: cm (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 4000; warmup = 2000; thin = 1;
    ##          total post-warmup draws = 8000
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##                 Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)       0.36      0.09     0.20     0.57 1.00     2284     4129
    ## sd(s_Intercept)     0.22      0.21     0.01     0.78 1.00     5441     3892
    ## 
    ## Regression Coefficients:
    ##             Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept       6.44      0.11     6.22     6.65 1.00     2276     3312
    ## s_Intercept     2.52      0.41     1.82     3.40 1.00     8214     4849
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_dropout_re)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-2-2.png)<!-- -->

``` r
fit_dropout_spline <- brm(
  formula=bf(
    Rc | vint(C, Mc, Rm, Mm) ~ 1 + s(Year, k=4) + (1 | BY),
    s ~ 1 + s(Year, k=4) + (1 | BY)
    ),
  data=cm,
  family=lp_hyp_dropout,
  stanvars=stanvars_dropout,
  prior=c(
    prior(exponential(3), class="sd", dpar="mu"),
    prior(exponential(3), class="sds", dpar="mu"),
    prior(normal(0, 1), class="Intercept", dpar="s"), # weakly informative prior on s
    prior(exponential(3), class="sd", dpar="s"),
    prior(exponential(3), class="sds", dpar="s")),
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
    ## Chain 1: Gradient evaluation took 6.2e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.62 seconds.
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
    ## Chain 1:  Elapsed Time: 1.143 seconds (Warm-up)
    ## Chain 1:                0.966 seconds (Sampling)
    ## Chain 1:                2.109 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 1e-05 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.1 seconds.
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
    ## Chain 2:  Elapsed Time: 1.276 seconds (Warm-up)
    ## Chain 2:                0.803 seconds (Sampling)
    ## Chain 2:                2.079 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 2.2e-05 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.22 seconds.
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
    ## Chain 3:  Elapsed Time: 1.134 seconds (Warm-up)
    ## Chain 3:                1.289 seconds (Sampling)
    ## Chain 3:                2.423 seconds (Total)
    ## Chain 3: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 4).
    ## Chain 4: 
    ## Chain 4: Gradient evaluation took 9e-06 seconds
    ## Chain 4: 1000 transitions using 10 leapfrog steps per transition would take 0.09 seconds.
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
    ## Chain 4:  Elapsed Time: 1.295 seconds (Warm-up)
    ## Chain 4:                0.913 seconds (Sampling)
    ## Chain 4:                2.208 seconds (Total)
    ## Chain 4:

``` r
fit_dropout_spline
```

    ##  Family: lp_hyp_dropout 
    ##   Links: mu = log; s = logit 
    ## Formula: Rc | vint(C, Mc, Rm, Mm) ~ 1 + s(Year, k = 4) + (1 | BY) 
    ##          s ~ 1 + s(Year, k = 4) + (1 | BY)
    ##    Data: cm (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 4000; warmup = 2000; thin = 1;
    ##          total post-warmup draws = 8000
    ## 
    ## Smoothing Spline Hyperparameters:
    ##                Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sds(sYear_1)       0.43      0.40     0.01     1.45 1.00     2867     3420
    ## sds(s_sYear_1)     0.33      0.34     0.01     1.23 1.00     6376     2932
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##                 Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)       0.34      0.10     0.19     0.58 1.00     2220     4003
    ## sd(s_Intercept)     0.24      0.22     0.01     0.82 1.00     5463     3365
    ## 
    ## Regression Coefficients:
    ##             Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept       6.44      0.10     6.23     6.65 1.00     2640     4110
    ## s_Intercept     2.66      0.45     1.91     3.66 1.00     6112     4623
    ## sYear_1         0.40      0.96    -1.69     2.23 1.00     2981     3513
    ## s_sYear_1      -0.06      3.21    -6.14     6.81 1.00     5366     4727
    ## 
    ## Further Distributional Parameters:
    ##                Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## s_sYear_1[1]      -0.04      0.55    -1.37     1.07 1.00     3956     3434
    ## s_sYear_1[2]      -0.39      0.61    -2.00     0.33 1.00     2777     3416
    ## s_s_sYear_1[1]     0.01      0.47    -1.03     1.09 1.00     7651     6724
    ## s_s_sYear_1[2]    -0.01      0.46    -1.06     0.95 1.00     8072     6627
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_dropout_spline, ask=FALSE)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-2-3.png)<!-- -->![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-2-4.png)<!-- -->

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
  # if user requests a specific dpar (e.g., dpar="s" or dpar="mu"), return it directly
  dpar <- prep$dpar
  if (!is.null(dpar)){return(brms::get_dpar(prep, dpar))}
  # otherwise, return expected value of the response: E[Rc] = Mc * (C / N)
  mu <- brms::get_dpar(prep, "mu") # matrix: draws x observations
  Rc <- prep$data$Y
  C <- prep$data$vint1
  Mc <- prep$data$vint2
  U_spawn <- C-Rc+Mc
  N <- sweep(mu, 2, U_spawn, "+")
  # expected carcass matches across draws and observations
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


summarize_dropout_fit <- function(fit_obj, df){
  N_unobs <- posterior_linpred(fit_obj, dpar="mu", transform=TRUE)
  s_draws <- posterior_linpred(fit_obj, dpar="s", transform=TRUE)
  U_spawn <- df$C-df$Rc+df$Mc
  U_mig <- df$C-df$Rm+df$Mm
  N_spawn <- sweep(N_unobs, 2, U_spawn, "+")
  N_run <- pmax(N_spawn/s_draws, matrix(U_mig, nrow=nrow(s_draws), ncol=ncol(s_draws), byrow=TRUE))
  data.frame(
    year=df$BY,
    observed_min=U_spawn,
    N_median=apply(N_spawn, 2, median) |> round(),
    N_low95=apply(N_spawn, 2, quantile, 0.025) |> round(),
    N_high95=apply(N_spawn, 2, quantile, 0.975) |> round(),
    s_median=apply(s_draws, 2, median) |> round(3),
    s_low95=apply(s_draws, 2, quantile, 0.025) |> round(3),
    s_high95=apply(s_draws, 2, quantile, 0.975) |> round(3),
    Nrun_median=apply(N_run, 2, median) |> round(),
    Nrun_low95=apply(N_run, 2, quantile, 0.025) |> round(),
    Nrun_high95=apply(N_run, 2, quantile, 0.975) |> round())}

(summary_dropout <- summarize_dropout_fit(fit_dropout, cm))
```

    ##    year observed_min N_median N_low95 N_high95 s_median s_low95 s_high95
    ## 1  2008          521     1160    1100     1223    0.912   0.853    0.964
    ## 2  2009          767     1406    1346     1469    0.912   0.853    0.964
    ## 3  2010          367     1006     946     1069    0.912   0.853    0.964
    ## 4  2011          908     1547    1487     1610    0.912   0.853    0.964
    ## 5  2012          941     1580    1520     1643    0.912   0.853    0.964
    ## 6  2013          530     1169    1109     1232    0.912   0.853    0.964
    ## 7  2014          165      804     744      867    0.912   0.853    0.964
    ## 8  2015          115      754     694      817    0.912   0.853    0.964
    ## 9  2016          388     1027     967     1090    0.912   0.853    0.964
    ## 10 2017          441     1080    1020     1143    0.912   0.853    0.964
    ## 11 2018          379     1018     958     1081    0.912   0.853    0.964
    ## 12 2019          416     1055     995     1118    0.912   0.853    0.964
    ## 13 2020          645     1284    1224     1347    0.912   0.853    0.964
    ## 14 2021          629     1268    1208     1331    0.912   0.853    0.964
    ## 15 2022          692     1331    1271     1394    0.912   0.853    0.964
    ##    Nrun_median Nrun_low95 Nrun_high95
    ## 1         1274       1210        1346
    ## 2         1543       1471        1630
    ## 3         1105       1046        1170
    ## 4         1698       1620        1793
    ## 5         1734       1655        1831
    ## 6         1283       1220        1357
    ## 7          883        828         942
    ## 8          828        773         887
    ## 9         1128       1069        1194
    ## 10        1186       1125        1254
    ## 11        1118       1059        1184
    ## 12        1158       1098        1226
    ## 13        1410       1342        1489
    ## 14        1392       1325        1470
    ## 15        1461       1392        1543

``` r
(summary_dropout_re <- summarize_dropout_fit(fit_dropout_re, cm))
```

    ##    year observed_min N_median N_low95 N_high95 s_median s_low95 s_high95
    ## 1  2008          521     1566    1260     2046    0.922   0.832    0.973
    ## 2  2009          767     1234    1129     1365    0.926   0.857    0.975
    ## 3  2010          367      895     733     1126    0.923   0.847    0.974
    ## 4  2011          908     1598    1430     1811    0.923   0.849    0.975
    ## 5  2012          941     1724    1558     1931    0.924   0.850    0.974
    ## 6  2013          530      992     895     1107    0.926   0.857    0.976
    ## 7  2014          165      516     397      692    0.924   0.847    0.975
    ## 8  2015          115      540     371      798    0.923   0.842    0.975
    ## 9  2016          388     1066     869     1356    0.923   0.839    0.974
    ## 10 2017          441     1058     924     1218    0.924   0.846    0.975
    ## 11 2018          379     1131     910     1471    0.922   0.839    0.974
    ## 12 2019          416      962     819     1154    0.924   0.846    0.975
    ## 13 2020          645     1412    1187     1742    0.922   0.841    0.973
    ## 14 2021          629     1506    1292     1810    0.922   0.839    0.975
    ## 15 2022          692     1492    1345     1675    0.924   0.851    0.973
    ##    Nrun_median Nrun_low95 Nrun_high95
    ## 1         1712       1375        2240
    ## 2         1337       1218        1487
    ## 3          973        797        1227
    ## 4         1738       1552        1983
    ## 5         1874       1690        2103
    ## 6         1075        968        1205
    ## 7          562        429         760
    ## 8          589        402         867
    ## 9         1162        945        1481
    ## 10        1149       1002        1331
    ## 11        1232        994        1606
    ## 12        1045        887        1256
    ## 13        1538       1287        1906
    ## 14        1640       1401        1976
    ## 15        1621       1458        1827

``` r
(summary_dropout_spline <- summarize_dropout_fit(fit_dropout_spline, cm))
```

    ##    year observed_min N_median N_low95 N_high95 s_median s_low95 s_high95
    ## 1  2008          521     1549    1231     2036    0.928   0.757    0.991
    ## 2  2009          767     1237    1121     1371    0.932   0.828    0.989
    ## 3  2010          367      888     728     1109    0.931   0.821    0.987
    ## 4  2011          908     1593    1426     1802    0.932   0.841    0.985
    ## 5  2012          941     1720    1549     1927    0.931   0.850    0.983
    ## 6  2013          530      992     897     1109    0.934   0.864    0.981
    ## 7  2014          165      518     399      687    0.933   0.852    0.981
    ## 8  2015          115      535     368      772    0.932   0.850    0.980
    ## 9  2016          388     1059     864     1337    0.931   0.839    0.980
    ## 10 2017          441     1058     923     1226    0.932   0.847    0.983
    ## 11 2018          379     1135     915     1475    0.929   0.830    0.986
    ## 12 2019          416      974     824     1168    0.929   0.829    0.987
    ## 13 2020          645     1430    1199     1763    0.926   0.807    0.990
    ## 14 2021          629     1530    1305     1829    0.925   0.791    0.991
    ## 15 2022          692     1508    1342     1697    0.928   0.794    0.993
    ##    Nrun_median Nrun_low95 Nrun_high95
    ## 1         1693       1353        2243
    ## 2         1334       1207        1502
    ## 3          961        788        1206
    ## 4         1720       1534        1964
    ## 5         1854       1667        2086
    ## 6         1067        962        1195
    ## 7          556        430         744
    ## 8          577        397         841
    ## 9         1145        933        1451
    ## 10        1142        997        1328
    ## 11        1231        991        1605
    ## 12        1054        890        1267
    ## 13        1559       1302        1932
    ## 14        1668       1415        2019
    ## 15        1642       1458        1882

``` r
# compute LOO-CV for each model
fit_dropout <- add_criterion(fit_dropout, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)
  
fit_dropout_re <- add_criterion(fit_dropout_re, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

fit_dropout_spline <- add_criterion(fit_dropout_spline, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

# compare predictive accuracy
loo_compare(fit_dropout, fit_dropout_re, fit_dropout_spline, criterion="loo")
```

    ##               model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_dropout_re       0.0     0.0      NA                    
    ##  fit_dropout_spline      -0.8     1.8    0.67   N < 100          
    ##         fit_dropout     -20.0     7.5    1.00   N < 100

``` r
loo_compare(fit_dropout, fit_dropout_re, fit_dropout_spline, criterion="waic")
```

    ##               model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##      fit_dropout_re       0.0     0.0      NA                    
    ##  fit_dropout_spline      -0.2     0.5    0.64   N < 100          
    ##         fit_dropout     -25.3     8.3    1.00   N < 100

Bayesian Multilevel CKMR Modeling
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
  save_pars=save_pars(all=TRUE),
  # cores=4,
  iter=4000,
  warmup=2000, 
  init=0,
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
    ## Chain 1: Gradient evaluation took 1.4e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.14 seconds.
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
    ## Chain 1:                0.048 seconds (Sampling)
    ## Chain 1:                0.08 seconds (Total)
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
    ## Chain 2:                0.039 seconds (Sampling)
    ## Chain 2:                0.071 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.031 seconds (Warm-up)
    ## Chain 3:                0.035 seconds (Sampling)
    ## Chain 3:                0.066 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.03 seconds (Warm-up)
    ## Chain 4:                0.028 seconds (Sampling)
    ## Chain 4:                0.058 seconds (Total)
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
    ## Intercept     6.51      0.05     6.40     6.62 1.00     2002     1974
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
  # cores=4,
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
    ## Chain 1: Gradient evaluation took 3.6e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.36 seconds.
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
    ## Chain 1:  Elapsed Time: 0.124 seconds (Warm-up)
    ## Chain 1:                0.09 seconds (Sampling)
    ## Chain 1:                0.214 seconds (Total)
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
    ## Chain 2:  Elapsed Time: 0.114 seconds (Warm-up)
    ## Chain 2:                0.094 seconds (Sampling)
    ## Chain 2:                0.208 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.14 seconds (Warm-up)
    ## Chain 3:                0.094 seconds (Sampling)
    ## Chain 3:                0.234 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.11 seconds (Warm-up)
    ## Chain 4:                0.071 seconds (Sampling)
    ## Chain 4:                0.181 seconds (Total)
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
    ## sd(Intercept)     0.29      0.10     0.12     0.50 1.01     1267     1575
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.48      0.10     6.27     6.67 1.00     1840     1972
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_re)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-2.png)<!-- -->

``` r
# fit random intercept model w/ smooth trend
fit_spline <- brm(
  formula=R|vint(C, M) ~ 1 + s(Year, k=5) + (1|BY),
  data=dat,
  family=lp_hyper_smooth,
  stanvars=stanvars,
  prior=c(
    prior(exponential(3), class="sd"),
    prior(exponential(3), class="sds")),
  # cores=4,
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
    ## Chain 1:  Elapsed Time: 0.286 seconds (Warm-up)
    ## Chain 1:                0.197 seconds (Sampling)
    ## Chain 1:                0.483 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 6e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.06 seconds.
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
    ## Chain 2:  Elapsed Time: 1.986 seconds (Warm-up)
    ## Chain 2:                3.164 seconds (Sampling)
    ## Chain 2:                5.15 seconds (Total)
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
    ## Chain 3:  Elapsed Time: 0.274 seconds (Warm-up)
    ## Chain 3:                0.216 seconds (Sampling)
    ## Chain 3:                0.49 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 0.354 seconds (Warm-up)
    ## Chain 4:                0.379 seconds (Sampling)
    ## Chain 4:                0.733 seconds (Total)
    ## Chain 4:

``` r
fit_spline
```

    ##  Family: lp_hyper_smooth 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 + s(Year, k = 5) + (1 | BY) 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 2000; warmup = 1000; thin = 1;
    ##          total post-warmup draws = 4000
    ## 
    ## Smoothing Spline Hyperparameters:
    ##              Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sds(sYear_1)     0.38      0.32     0.01     1.26 1.53     1456     1138
    ## 
    ## Multilevel Hyperparameters:
    ## ~BY (Number of levels: 15) 
    ##               Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sd(Intercept)     6.24     10.36     0.06    24.18 1.53        7       NA
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     4.78      2.95    -0.32     6.65 1.53        7       12
    ## sYear_1       0.24      0.83    -1.44     2.00 1.06       45     1530
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_spline)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-3.png)<!-- -->

``` r
# fit model w/ Gaussian Process
fit_gp <- brm(
  formula=R|vint(C, M) ~ 1 + gp(Year),
  data=dat,
  family=lp_hyper_smooth,
  stanvars=stanvars,
  prior=c(prior(exponential(3), class="sdgp")),
  # cores=4, 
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
    ## Chain 1: Gradient evaluation took 5.4e-05 seconds
    ## Chain 1: 1000 transitions using 10 leapfrog steps per transition would take 0.54 seconds.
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
    ## Chain 1:  Elapsed Time: 1.038 seconds (Warm-up)
    ## Chain 1:                0.777 seconds (Sampling)
    ## Chain 1:                1.815 seconds (Total)
    ## Chain 1: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 2).
    ## Chain 2: 
    ## Chain 2: Gradient evaluation took 8e-06 seconds
    ## Chain 2: 1000 transitions using 10 leapfrog steps per transition would take 0.08 seconds.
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
    ## Chain 2:  Elapsed Time: 0.919 seconds (Warm-up)
    ## Chain 2:                0.643 seconds (Sampling)
    ## Chain 2:                1.562 seconds (Total)
    ## Chain 2: 
    ## 
    ## SAMPLING FOR MODEL 'anon_model' NOW (CHAIN 3).
    ## Chain 3: 
    ## Chain 3: Gradient evaluation took 7e-06 seconds
    ## Chain 3: 1000 transitions using 10 leapfrog steps per transition would take 0.07 seconds.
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
    ## Chain 3:  Elapsed Time: 1.068 seconds (Warm-up)
    ## Chain 3:                1.108 seconds (Sampling)
    ## Chain 3:                2.176 seconds (Total)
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
    ## Chain 4:  Elapsed Time: 1.084 seconds (Warm-up)
    ## Chain 4:                1.057 seconds (Sampling)
    ## Chain 4:                2.141 seconds (Total)
    ## Chain 4:

``` r
fit_gp
```

    ##  Family: lp_hyper_smooth 
    ##   Links: mu = log 
    ## Formula: R | vint(C, M) ~ 1 + gp(Year) 
    ##    Data: dat (Number of observations: 15) 
    ##   Draws: 4 chains, each with iter = 4000; warmup = 2000; thin = 1;
    ##          total post-warmup draws = 8000
    ## 
    ## Gaussian Process Hyperparameters:
    ##                Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## sdgp(gpYear)       0.41      0.21     0.11     0.91 1.00     1292     2288
    ## lscale(gpYear)     0.13      0.08     0.07     0.38 1.01      856      934
    ## 
    ## Regression Coefficients:
    ##           Estimate Est.Error l-95% CI u-95% CI Rhat Bulk_ESS Tail_ESS
    ## Intercept     6.50      0.24     6.02     6.99 1.00     3588     3592
    ## 
    ## Draws were sampled using sampling(NUTS). For each parameter, Bulk_ESS
    ## and Tail_ESS are effective sample size measures, and Rhat is the potential
    ## scale reduction factor on split chains (at convergence, Rhat = 1).

``` r
plot(fit_gp)
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-4.png)<!-- -->

``` r
# recover total population draws N_t = U_t + N_unobs_t
N_unobs_draws <- exp(posterior_linpred(fit))

N_unobs_draws_re <- exp(posterior_linpred(fit_re))

N_unobs_draws_spline <- exp(posterior_linpred(fit_spline))

N_unobs_draws_gp <- exp(posterior_linpred(fit_gp))

U_vec <- dat$C - dat$R + dat$M

N_total_draws <- sweep(N_unobs_draws, 2, U_vec, "+")

N_total_draws_re <- sweep(N_unobs_draws_re, 2, U_vec, "+")

N_total_draws_spline <- sweep(N_unobs_draws_spline, 2, U_vec, "+")

N_total_draws_gp <- sweep(N_unobs_draws_gp, 2, U_vec, "+")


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
    ## 1  2008          521     1193    1125     1270
    ## 2  2009          767     1439    1371     1516
    ## 3  2010          367     1039     971     1116
    ## 4  2011          908     1580    1512     1657
    ## 5  2012          941     1613    1545     1690
    ## 6  2013          530     1202    1134     1279
    ## 7  2014          165      837     769      914
    ## 8  2015          115      787     719      864
    ## 9  2016          388     1060     992     1137
    ## 10 2017          441     1113    1045     1190
    ## 11 2018          379     1051     983     1128
    ## 12 2019          416     1088    1020     1165
    ## 13 2020          645     1317    1249     1394
    ## 14 2021          629     1301    1233     1378
    ## 15 2022          692     1364    1296     1441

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
    ## 1  2008          521     1424    1141     1960
    ## 2  2009          767     1297    1154     1473
    ## 3  2010          367      949     733     1228
    ## 4  2011          908     1615    1428     1882
    ## 5  2012          941     1729    1542     2003
    ## 6  2013          530     1049     918     1218
    ## 7  2014          165      623     423      868
    ## 8  2015          115      638     401      935
    ## 9  2016          388     1066     842     1406
    ## 10 2017          441     1087     925     1311
    ## 11 2018          379     1099     866     1478
    ## 12 2019          416     1006     829     1233
    ## 13 2020          645     1381    1142     1774
    ## 14 2021          629     1462    1231     1831
    ## 15 2022          692     1506    1327     1750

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

    ##    year observed_min N_median N_low95     N_high95
    ## 1  2008          521     1484    1092 1.107981e+18
    ## 2  2009          767     1331    1153 4.763469e+34
    ## 3  2010          367      886     687 1.182000e+03
    ## 4  2011          908     1538     908 1.830000e+03
    ## 5  2012          941     1643     941 1.967000e+03
    ## 6  2013          530     1011     530 1.189000e+03
    ## 7  2014          165      568     165 8.330000e+02
    ## 8  2015          115      567     115 8.830000e+02
    ## 9  2016          388      987     388 1.363000e+03
    ## 10 2017          441     1043     441 1.282000e+03
    ## 11 2018          379     1045     379 1.442000e+03
    ## 12 2019          416      988     416 1.261000e+03
    ## 13 2020          645     1357     645 1.772000e+03
    ## 14 2021          629     1442     629 1.857000e+03
    ## 15 2022          692     1499     692 1.776000e+03

``` r
(
  summary_gp <- data.frame(
    year=dat$BY,
    observed_min=U_vec,
    N_median=apply(N_total_draws_gp, 2, median) |> round(),
    N_low95 =apply(N_total_draws_gp, 2, quantile, 0.025) |> round(),
    N_high95=apply(N_total_draws_gp, 2, quantile, 0.975) |> round())
)
```

    ##    year observed_min N_median N_low95 N_high95
    ## 1  2008          521     1305    1075     1774
    ## 2  2009          767     1353    1198     1536
    ## 3  2010          367      941     754     1131
    ## 4  2011          908     1605    1450     1844
    ## 5  2012          941     1657    1489     1904
    ## 6  2013          530     1052     925     1200
    ## 7  2014          165      566     406      810
    ## 8  2015          115      563     386      791
    ## 9  2016          388      967     798     1198
    ## 10 2017          441     1101     951     1322
    ## 11 2018          379     1043     870     1286
    ## 12 2019          416     1084     886     1315
    ## 13 2020          645     1404    1205     1686
    ## 14 2021          629     1495    1293     1809
    ## 15 2022          692     1545    1362     1789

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
```

    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.
    ## Error in validate_ll(log_ratios) : NAs not allowed in input.

``` r
fit_gp <- add_criterion(fit_gp, criterion=c("loo", "waic"), moment_match=TRUE, reloo=TRUE, overwrite=TRUE)

# compare predictive accuracy
loo_compare(fit, fit_re, fit_spline, fit_gp)
```

    ##       model elpd_diff se_diff p_worse diag_diff diag_elpd
    ##  fit_spline       0.0     0.0      NA                    
    ##      fit_re   -1077.0  1086.7    0.84   N < 100          
    ##      fit_gp   -1078.2  1086.0    0.84   N < 100          
    ##         fit   -1082.6  1087.0    0.84   N < 100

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
  geom_ribbon(aes(ymin=N_low95, ymax=N_high95, fill="95% Credible Interval"), alpha=0.20) +
  geom_line(aes(y=N_mean, color="Bayesian Posterior mean")) +
  geom_point(aes(y=chapman_est, shape="Chapman Point Estimate"), color="black", size=2.5, stroke=1) +
  scale_x_continuous(breaks=seq(2008, 2022, by=2)) +
  scale_fill_manual(name=NULL, values=c("95% Credible Interval"="#2b8cbe", "50% Credible Interval"="#2b8cbe")) +
  scale_color_manual(name=NULL, values=c("Bayesian Posterior mean"="#08589e", "Redd-Based Estimate"="grey55")) +
  scale_shape_manual(name=NULL, values=c("Chapman Point Estimate"=4)) +
  labs(
    title="Hypergeometric Lincoln-Petersen with partial pooling",
    x="Year",
    y="Estimated Escapement (N)") +
  theme_minimal(base_size=13) +
  theme(
    legend.position="bottom",
    panel.grid.major.x=element_blank(), 
    panel.grid.minor.x=element_blank())
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-5.png)<!-- -->

``` r
#
plot_df_spline <- 
  mutate(
    dat,
    observed_min=U_vec,
    chapman_est=((M + 1) * (C + 1) / (R + 1)) - 1,
    N_mean=apply(N_total_draws_spline, 2, mean),
    N_low50=apply(N_total_draws_spline, 2, quantile, 0.25),
    N_high50=apply(N_total_draws_spline, 2, quantile, 0.75),
    N_low95=apply(N_total_draws_spline, 2, quantile, 0.025),
    N_high95=apply(N_total_draws_spline, 2, quantile, 0.975))

# 3. Plot multi-year population trajectory
ggplot(plot_df_spline, aes(x=BY)) +
  geom_col(aes(y=N_redd, color="Redd-Based Estimate"), fill="grey85", width=0.5) +
  geom_ribbon(aes(ymin=N_low95, ymax=N_high95, fill="95% Credible Interval"), alpha=0.20) +
  geom_line(aes(y=N_mean, color="Bayesian Posterior mean")) +
  geom_point(aes(y=chapman_est, shape="Chapman Point Estimate"), color="black", size=2.5, stroke=1) +
  scale_x_continuous(breaks=seq(2008, 2022, by=2)) +
  scale_fill_manual(name=NULL, values=c("95% Credible Interval"="#2b8cbe", "50% Credible Interval"="#2b8cbe")) +
  scale_color_manual(name=NULL, values=c("Bayesian Posterior mean"="#08589e", "Redd-Based Estimate"="grey55")) +
  scale_shape_manual(name=NULL, values=c("Chapman Point Estimate"=4)) +
  labs(
    title="Hypergeometric Lincoln-Petersen state-space spline with partial pooling",
    x="Year",
    y="Estimated Escapement (N)") +
  theme_minimal(base_size=13) +
  theme(
    legend.position="bottom",
    panel.grid.major.x=element_blank(), 
    panel.grid.minor.x=element_blank())
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-6.png)<!-- -->

``` r
#
plot_df_gp <- 
  mutate(
    dat,
    observed_min=U_vec,
    chapman_est=((M + 1) * (C + 1) / (R + 1)) - 1,
    N_mean=apply(N_total_draws_gp, 2, mean),
    N_low50=apply(N_total_draws_gp, 2, quantile, 0.25),
    N_high50=apply(N_total_draws_gp, 2, quantile, 0.75),
    N_low95=apply(N_total_draws_gp, 2, quantile, 0.025),
    N_high95=apply(N_total_draws_gp, 2, quantile, 0.975))

ggplot(plot_df_gp, aes(x=BY)) +
  geom_col(aes(y=N_redd, color="Redd-Based Estimate"), fill="grey85", width=0.5) +
  geom_ribbon(aes(ymin=N_low95, ymax=N_high95, fill="95% Credible Interval"), alpha=0.20) +
  geom_line(aes(y=N_mean, color="Bayesian Posterior mean")) +
  geom_point(aes(y=chapman_est, shape="Chapman Point Estimate"), color="black", size=2.5, stroke=1) +
  scale_x_continuous(breaks=seq(2008, 2022, by=2)) +
  scale_fill_manual(name=NULL, values=c("95% Credible Interval"="#2b8cbe", "50% Credible Interval"="#2b8cbe")) +
  scale_color_manual(name=NULL, values=c("Bayesian Posterior mean"="#08589e", "Redd-Based Estimate"="grey55")) +
  scale_shape_manual(name=NULL, values=c("Chapman Point Estimate"=4)) +
  labs(
    title="Hypergeometric Lincoln-Petersen state-space Gp with partial pooling",
    x="Year",
    y="Estimated Escapement (N)") +
  theme_minimal(base_size=13) +
  theme(
    legend.position="bottom",
    panel.grid.major.x=element_blank(), 
    panel.grid.minor.x=element_blank())
```

![](Bayesian-multilevel-ckmr_files/figure-gfm/unnamed-chunk-1-7.png)<!-- -->

library(cmdstanr)
library(posterior)
library(tidyverse)

by17_by25 <- readRDS("~/Library/CloudStorage/GoogleDrive-tmccraney@nwifc.org/My Drive/Stillaguamish/data/by17_by25.rds")

by17_by25 <- bind_rows(by17_by25, .id = "brood_year")


sage <- 
  group_by(by17_by25, brood_year, age) |> 
  count() |> 
  ungroup() |> 
  pivot_wider(names_from = age, names_prefix = "age", values_from = n) |> 
  rowwise() |>
  mutate(`age5+` = sum(age5, age6, na.rm = TRUE), brood_year = as.integer(brood_year)) |> 
  select(brood_year, age2, age3, age4, `age5+`)

# sageF <- select(filter(sage, Sex == 1), -Sex, -age0, -age1, -age6, -ageNA) |> filter(!is.na(age3)) |> colSums()
# 
# sageM <- select(filter(sage, Sex == 2), -Sex, -age0, -age1, -age6, -ageNA) |> filter(!is.na(age3)) |> colSums()
# 
# sage_ <- select(sage, -Sex, -age0, -age1, -age6, -ageNA) |> filter(!is.na(age3)) |> colSums()

round(colSums(sage[-1])/sum(colSums(sage[-1])), 2)

sage

age_dat <- 
  tibble(brood_year = c(2008:2016, 2018), age2 = rep(0L, 10), age3 = rep(0L, 10), age4 = rep(0L, 10), `age5+` = rep(0L, 10))

age_mat <- bind_rows(age_dat, sage[1:5, ]) |> arrange(brood_year) |> column_to_rownames("brood_year") |> as.matrix()


# import Data (2008-2022)
dat <- 
  read_tsv("~/Google Drive/My Drive/Stillaguamish/BayesianCKMR/Smith_et_al_2024_tab3.txt")

# dat <- arrange(dat, BY)
# 
# n_yrs <- nrow(dat)
# 
# # total adults aged per year (sampled carcasses + migrating adults)
# # if only a subset of sampled adults are aged, multiply by e.g. 0.8
# n_aged <- round(dat$M * 0.7)
# 
# # sex-specific return age probabilities for Chinook (ages 2, 3, 4, 5):
# # males return younger (skewed toward age 3, with age 2 )
# # females mature later (skewed toward age 4, with age 5)
# p_male <- c(age2 = 0.2, age3 = 0.6, age4 = 0.2, age5 = 0.0)
# p_female <- c(age2 = 0.0, age3 = 0.25, age4 = 0.68, age5 = 0.07)
# 
# # simulate annual sex ratio (around 50/50 with slight year-to-year variation)
# prop_female <- rbeta(n_yrs, shape1 = 25, shape2 = 25)
# 
# # simulate age counts for each year
# age_sim <- matrix(0, nrow = n_yrs, ncol = 4, dimnames = list(NULL, c("age2", "age3", "age4", "age5")))
# 
# for (t in seq_len(n_yrs)) {
#   # blended population age structure for year t
#   p_year <- prop_female[t] * p_female + (1 - prop_female[t]) * p_male
#   # add realistic cohort/environmental year-to-year noise via Dirichlet
#   p_noisy <- rgamma(4, shape = p_year * 40, rate = 1)
#   p_noisy <- p_noisy / sum(p_noisy)
#   # draw multinomial age counts matching annual sample size
#   age_sim[t, ] <- as.vector(rmultinom(1, size = n_aged[t], prob = p_noisy))
# }
# 
# # attach simulated age columns to dataframe
# dat <- bind_cols(dat, as.data.frame(age_sim))

# compile the Stan model
mod <- cmdstan_model("../Stillaguamish/1sex-trad-simp-ckmr-ssm.stan")

# prepare data list from dataframe `dat` (sorted chronologically by BY/year)
# dat <- arrange(dat, BY)

# rownames(age_sim) <- 2008:2022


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

# safe initial values (starts unobserved spawners equal to observed minimum U)
U_init <- dat$C - dat$R + dat$M

init_fun <- function(){
  list(
    log_mu = log(pmax(U_init, 10)),
    mu_logit_s = 1.5,
    sigma_logit_s = 0.2,
    z_logit_s = rep(0, nrow(dat)),
    log_alpha = 1.5,
    beta_scaled = 0.2,
    sigma_proc = 0.3,
    mu_log_init = log(mean(U_init) * 2),
    sigma_log_init = 0.5,
    p_age = c(0.10, 0.40, 0.45, 0.05))}

# fit via cmdstanr
fit_ssm <- mod$sample(
  data = stan_data,
  init = init_fun,
  chains = 4,
  parallel_chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.999,
  max_treedepth = 10)

# check HMC diagnostics (should show 0 divergences)
fit_ssm$diagnostic_summary()

# extract and summarize draws in exact format
N_draws <- fit_ssm$draws("N", format = "draws_matrix")

(
fit_summary <- 
  tibble(
    year = dat$BY,
    number_observed = U_init,
    N = apply(N_draws, 2, median) |> round(),
    N_L95 = apply(N_draws, 2, quantile, 0.025) |> round(),
    N_U95 = apply(N_draws, 2, quantile, 0.975) |> round(),
    N_Chapman = dat$N_hyp, 
    N_redd = dat$N_redd)
)

ggplot(fit_summary, aes(x = year)) +
  geom_col(aes(y = N_redd, fill = "N_redd")) +
  geom_pointrange(aes(y = N, ymin = N_L95, ymax = N_U95, shape = "N"), fill = "white") +
  geom_point(aes(y = N_Chapman, shape = "N_Chapman"), size =3, stroke = 1) +
  scale_shape_manual(values = c(N = 21, N_Chapman = 4), name = NULL) +
  scale_fill_manual(values = c(N_redd = "gray"), name = NULL)



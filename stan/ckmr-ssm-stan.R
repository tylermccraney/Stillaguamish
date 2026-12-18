library(tidyverse)
library(cmdstanr)
library(posterior)

ped17 <- readRDS("../data/ped17.rds")
ped19 <- readRDS("../data/ped19.rds")
ped20 <- readRDS("../data/ped20.rds")
ped21 <- readRDS("../data/ped21.rds")
ped22 <- readRDS("../data/ped22.rds")
ped23 <- readRDS("../data/ped23.rds")
ped24 <- readRDS("../data/ped24.rds")
ped25 <- readRDS("../data/ped25.rds")

by17_by25 <- readRDS("../data/by17_by25.rds")

by25 <- by17_by25$`2025` |> mutate(brood_year=2025)
by24 <- by17_by25$`2024` |> mutate(brood_year=2024)
by23 <- by17_by25$`2023` |> mutate(brood_year=2023)
by22 <- by17_by25$`2022` |> mutate(brood_year=2022)
by21 <- by17_by25$`2021` |> mutate(brood_year=2021)
by20 <- by17_by25$`2020` |> mutate(brood_year=2020)
by19 <- by17_by25$`2019` |> mutate(brood_year=2019)
by17 <- by17_by25$`2017` |> mutate(brood_year=2017)

get1sex <- function(Pedigree, LifeHistData){
  require(tidyr)
  require(dplyr)
  ped <- 
    Pedigree$Pedigree
  brood_year <- 
    distinct(LifeHistData, brood_year)[[1, 1]]
  adults <- 
    filter(LifeHistData, Life_history=="adult")
  offspring_ped <- 
    inner_join(
      x=ped, 
      y=filter(LifeHistData, Life_history=="smolt") |> rename(id=ID))
  dams_by_yr <- 
    filter(offspring_ped, !is.na(dam)) |> distinct(parent_id=dam)
  sires_by_yr <- 
    filter(offspring_ped, !is.na(sire)) |> distinct(parent_id=sire)
  adult_counts <-
    summarise(
      adults,
      Mc=sum(Life_history=="adult"),
      Mm=sum(is.na(Life_history)))
  total_matches <-
    inner_join(x=bind_rows(dams_by_yr, sires_by_yr), y=adults, by=join_by(parent_id==ID)) |>
    summarise(
      Rc=sum(Life_history=="adult"),
      Rm=sum(is.na(Life_history))) |>
    as_tibble()
  ckmr_df <-
    bind_cols(
      brood_year=brood_year,
      tibble(Cf=nrow(dams_by_yr)),
      tibble(Cm=nrow(sires_by_yr)),
      adult_counts,
      total_matches) |>
    mutate(C=Cf+Cm)
  select(ckmr_df, brood_year, C, M=Mc, R=Rc) |>
    column_to_rownames("brood_year")}


get2sex <- function(Pedigree, LifeHistData){
  require(tidyr)
  require(dplyr)
  ped <-
    Pedigree$Pedigree
  brood_year <-
    distinct(LifeHistData, brood_year)[[1, 1]]
  adults <-
    filter(LifeHistData, Life_history=="adult")
  offspring_ped <-
    inner_join(
      x=ped,
      y=filter(LifeHistData, Life_history=="smolt") |> rename(id=ID))
  dams_by_yr <-
    filter(offspring_ped, !is.na(dam)) |> distinct(parent_id=dam)
  sires_by_yr <-
    filter(offspring_ped, !is.na(sire)) |> distinct(parent_id=sire)
  adult_counts <-
    summarise(
      adults,
      M=sum(Life_history=="adult"),
      Mf=sum(Life_history=="adult" & Sex==1, na.rm=TRUE),
      Mm=sum(Life_history=="adult" & Sex==2, na.rm=TRUE))
  female_matches <-
    inner_join(x=dams_by_yr, y=filter(adults, Sex==1), by=join_by(parent_id==ID)) |>
    summarise(Rf=sum(Life_history=="adult")) |>
    as_tibble()
  male_matches <-
    inner_join(x=sires_by_yr, y=filter(adults, Sex==2), by=join_by(parent_id==ID)) |>
    summarise(Rm=sum(Life_history=="adult")) |>
    as_tibble()
  total_matches <-
    inner_join(x=bind_rows(dams_by_yr, sires_by_yr), y=adults, by=join_by(parent_id==ID)) |>
    summarise(R=sum(Life_history=="adult")) |>
    as_tibble()
  ckmr_df <-
    bind_cols(
      brood_year=brood_year,
      tibble(Cf=nrow(dams_by_yr)),
      tibble(Cm=nrow(sires_by_yr)),
      adult_counts,
      female_matches,
      male_matches,
      total_matches) |>
    mutate(C=Cf+Cm)
  select(
    ckmr_df,
    brood_year,
    C, C_F=Cf, C_M=Cm,
    M, M_F=Mf, M_M=Mm,
    R, R_F=Rf, R_M=Rm) |>
    column_to_rownames("brood_year")}

mr1sex <- 
  bind_rows(
    get1sex(Pedigree=ped17, LifeHistData=by17), 
    get1sex(Pedigree=ped19, LifeHistData=by19), 
    get1sex(Pedigree=ped20, LifeHistData=by20), 
    get1sex(Pedigree=ped21, LifeHistData=by21), 
    get1sex(Pedigree=ped22, LifeHistData=by22), 
    get1sex(Pedigree=ped23, LifeHistData=by23), 
    get1sex(Pedigree=ped24, LifeHistData=by24), 
    get1sex(Pedigree=ped25, LifeHistData=by25))


mr2sex <- 
  bind_rows(
    get2sex(Pedigree=ped17, LifeHistData=by17), 
    get2sex(Pedigree=ped19, LifeHistData=by19), 
    get2sex(Pedigree=ped20, LifeHistData=by20), 
    get2sex(Pedigree=ped21, LifeHistData=by21), 
    get2sex(Pedigree=ped22, LifeHistData=by22), 
    get2sex(Pedigree=ped23, LifeHistData=by23), 
    get2sex(Pedigree=ped24, LifeHistData=by24), 
    get2sex(Pedigree=ped25, LifeHistData=by25))

mr1sex
mr2sex

lh <- 
  bind_rows(
    by17,
    by19,
    by20,
    by21,
    by22,
    by23,
    by24,
    by25) %>% 
  select(where(~!all(is.na(.x)))) |>
  mutate(brood_year=as.double(brood_year))

age1sex <- 
  filter(lh, Life_history=="adult") |> 
  group_by(brood_year, age) |> 
  count() |> 
  ungroup() |> 
  filter(!is.na(age)) |> 
  pivot_wider(names_from=age, names_prefix="age", names_sort=TRUE, values_from=n) |>
  column_to_rownames("brood_year") |> 
  replace_na(list(age6=0))

age1sex

age_F <- 
  filter(lh, Life_history=="adult", Sex==1) |> 
  group_by(brood_year, age) |> 
  count() |> 
  ungroup() |> 
  filter(!is.na(age)) |> 
  pivot_wider(names_from=age, names_prefix="age", names_sort=TRUE, values_from=n) |>
  column_to_rownames("brood_year") |> 
  replace_na(list(age2=0, age6=0))


age_M <- 
  filter(lh, Life_history=="adult", Sex==2) |> 
  group_by(brood_year, age) |> 
  count() |> 
  ungroup() |> 
  filter(!is.na(age)) |> 
  pivot_wider(names_from=age, names_prefix="age", names_sort=TRUE, values_from=n) |>
  column_to_rownames("brood_year") |> 
  replace_na(list(age5=0))

age_F

age_M

############################

`1sex-trad-simp-ckmr-ssm` <- cmdstan_model("1sex-trad-simp-ckmr-ssm.stan")

mr1sex <- bind_rows(mr1sex[1, ], data.frame(C=0, M=0, R=0, row.names=2018), mr1sex[-1, ])

age1sex <- bind_rows(age1sex[1, ], data.frame(age2=0, age3=0, age4=0, age5=0, age6=0, row.names=2018), age1sex[-1, ])

sd1sex <- 
  list(
    `T`=nrow(mr1sex),
    A=4L,
    ages=2L:5L,
    max_age=5L,
    C=as.integer(mr1sex$C),
    M=as.integer(mr1sex$M),
    R=as.integer(mr1sex$R),
    age_obs=as.matrix(age1sex[-5]))

U_init <- ifelse(mr1sex$M > 0, mr1sex$C - mr1sex$R + mr1sex$M, 0)

init1sex <- function() {
  list(
    log_mu=log(pmax(U_init, 10)),
    log_alpha=1.5,
    beta_scaled=0.2,
    sigma_proc=0.25,
    mu_log_init=log(mean(U_init[U_init > 0]) * 2),
    sigma_log_init=0.5,
    p_age=c(0.11, 0.4, 0.45, 0.04)
  )
}

# fit via cmdstanr
fit1sex <- `1sex-trad-simp-ckmr-ssm`$sample(
  data=sd1sex,
  init=init1sex,
  chains=4,
  parallel_chains=4,
  iter_warmup=2000,
  iter_sampling=2000,
  adapt_delta=0.99,
  max_treedepth=10)

# check HMC diagnostics (should show 0 divergences)
fit1sex$diagnostic_summary()

# Verify R-hat and ESS for key biological parameters
fit1sex$summary(c("log_alpha", "beta_scaled", "sigma_proc", "p_age"))

# Posterior predictive check: compare observed vs. simulated matches (95% PPI coverage)
R_rep <- fit1sex$draws("R_rep", format = "draws_matrix")

ppc1sex <- 
  data.frame(
    year=rownames(mr1sex),
    R_obs=mr1sex$R,
    R_lo95=apply(R_rep, 2, quantile, 0.025),
    R_hi95=apply(R_rep, 2, quantile, 0.975)) |>
  as_tibble()

ppc1sex


N_draws <- fit1sex$draws("N", format="draws_matrix")

sum1sex <- 
  data.frame(
    year=rownames(mr1sex),
    obs_min=ifelse(mr1sex$M > 0, mr1sex$C - mr1sex$R + mr1sex$M, 0),
    N_med=apply(N_draws, 2, median) |> round(),
    N_lo95=apply(N_draws, 2, quantile, 0.025) |> round(),
    N_hi95=apply(N_draws, 2, quantile, 0.975) |> round()) |>
  as_tibble()

sum1sex








# saveRDS(list(data=comboc, age_obs=age_mat), "../BayesianCKMR/2012-2023.RDS")





############################

`2sex-trad-simp-ckmr-ssm` <- cmdstan_model("2sex-trad-simp-ckmr-ssm.stan")

mr2sex <- bind_rows(mr2sex[1, ], data.frame(C=-9, C_F=-9, C_M=-9, M=-9, M_F=-9, M_M=-9, R=-9, R_F=-9, R_M=-9, row.names=2018), mr2sex[-1, ])

age_F <- bind_rows(age_F[1, ], data.frame(age2=0, age3=0, age4=0, age5=0, age6=0, row.names=2018), age_F[-1, ])
age_M <- bind_rows(age_M[1, ], data.frame(age2=0, age3=0, age4=0, age5=0, row.names=2018), age_M[-1, ])

sd2sex <- 
  list(
    `T`=nrow(mr2sex),
    A=4L,
    ages=2L:5L,
    max_age=5L,
    C=as.integer(mr2sex$C),
    Cf=as.integer(mr2sex$C_F),
    Cm=as.integer(mr2sex$C_M),
    Mc=as.integer(mr2sex$M),
    Mcf=as.integer(mr2sex$M_F),
    Mcm=as.integer(mr2sex$M_M),
    Rc=as.integer(mr2sex$R),
    Rcf=as.integer(mr2sex$R_F),
    Rcm=as.integer(mr2sex$R_M),
    age_obs_f=as.matrix(age_F[-5]),
    age_obs_m=as.matrix(age_M),
    alpha_age_f=c(0.05, 2.5, 6.45, 1.0),
    alpha_age_m=c(1.5, 5.5, 2.95, 0.05))


U_f_init <- ifelse(sd2sex$Cf > 0 & sd2sex$Mcf > 0, sd2sex$Cf - sd2sex$Rcf + sd2sex$Mcf, 0)
U_m_init <- ifelse(sd2sex$Cm > 0 & sd2sex$Mcm > 0, sd2sex$Cm - sd2sex$Rcm + sd2sex$Mcm, 0)

init_2sex_simplex <- function() {
  list(
    log_mu_f=log(pmax(U_f_init, 10)),
    log_mu_m=log(pmax(U_m_init, 10)),
    log_alpha=2.0,
    beta_scaled=0.5,
    sigma_proc_f=0.25,
    sigma_proc_m=0.25,
    phi_female=0.5,
    mu_log_init_f=log(mean(U_f_init[U_f_init > 0]) * 2),
    mu_log_init_m=log(mean(U_m_init[U_m_init > 0]) * 2),
    sigma_log_init=0.5,
    p_age_f=sd2sex$alpha_age_f / sum(sd2sex$alpha_age_f),
    p_age_m=sd2sex$alpha_age_m / sum(sd2sex$alpha_age_m)
  )
}

# fit via cmdstanr
fit2sex <- `2sex-trad-simp-ckmr-ssm`$sample(
  data=sd2sex,
  init=init_2sex_simplex,
  chains=4,
  parallel_chains=4,
  iter_warmup=2000,
  iter_sampling=2000,
  adapt_delta=0.99,
  max_treedepth=10)

# check HMC diagnostics (should show 0 divergences)
fit2sex$diagnostic_summary()

# Verify R-hat and ESS for key biological parameters
fit2sex$summary(c("log_alpha", "beta_scaled", "sigma_proc_f", "sigma_proc_m", "p_age_f", "p_age_m"))

# Posterior predictive check: compare observed vs. simulated matches (95% PPI coverage)
Rcf_rep <- fit2sex$draws("Rcf_rep", format = "draws_matrix")

ppc2sex <- 
  data.frame(
    year=rownames(mr2sex),
    R_obs=mr2sex$R,
    R_lo95=apply(R_rep, 2, quantile, 0.025),
    R_hi95=apply(R_rep, 2, quantile, 0.975)) |>
  as_tibble()

ppc2sex


N_f_draws <- fit2sex$draws("N_f", format="draws_matrix")
N_m_draws <- fit2sex$draws("N_m", format="draws_matrix")
N_total_draws <- fit2sex$draws("N_total", format="draws_matrix")

sum2sex <- 
  data.frame(
    year=rownames(mr2sex),
    obs_f_min=ifelse(mr2sex$M_F > 0, mr2sex$C_F - mr2sex$R_F + mr2sex$M_F, 0),
    obs_m_min=ifelse(mr2sex$M_M > 0, mr2sex$C_M - mr2sex$R_M + mr2sex$M_M, 0),
    N_f_med=apply(N_f_draws, 2, median) |> round(),
    N_f_lo95=apply(N_f_draws, 2, quantile, 0.025) |> round(),
    N_f_hi95=apply(N_f_draws, 2, quantile, 0.975) |> round(),
    N_m_med=apply(N_m_draws, 2, median) |> round(),
    N_m_lo95=apply(N_m_draws, 2, quantile, 0.025) |> round(),
    N_m_hi95=apply(N_m_draws, 2, quantile, 0.975) |> round(),
  ) |>
  as_tibble()

sum2sex



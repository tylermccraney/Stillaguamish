# --- 1. Dimensions & True Biological Parameters ---
T_years <- 20
ages <- c(2L, 3L, 4L, 5L)
A <- length(ages)
max_age <- max(ages)

# True Ricker & Process Parameters
log_alpha <- 1.5
beta_scaled <- 0.45
sigma_proc <- 0.15

# Initial Run Size Parameters (years 1..max_age)
mu_log_init <- 8   # ~3,000 returning adults
sigma_log_init <- 0.25

# Hierarchical Pre-Spawn Survival Parameters
mu_logit_s <- 2    # plogis(2) ≈ 0.88 survival from migration to spawning
sigma_logit_s <- 0.3

# True Age-at-Return Proportions (matching Dirichlet prior scale)
p_age <- c(0.12, 0.35, 0.49, 0.04)

# --- 2. Simulate Latent Population Dynamics ---
N_run_true <- numeric(T_years)
N_spawn_true <- numeric(T_years)
s_true <- numeric(T_years)
log_R_exp <- numeric(T_years)
age_props_cal <- matrix(0, nrow = T_years, ncol = A)

# Years 1 to max_age: Initialize N_run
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

# --- 3. Simulate Sampling & Hypergeometric Observations ---
# Sampling effort per year (adjust to test sparse/missing data)
C_obs <- sample(300L:800L, size = T_years, replace = TRUE) # Unique parents inferred from smolt/juvenile sampling
Mc_obs <- sample(50L:300L, size = T_years, replace = TRUE) # Genotyped carcasses
Mm_obs <- sample(50L:300L, size = T_years, replace = TRUE) # Genotyped migrating adults
n_aged <- (Mc_obs + Mm_obs) / sample((25:75) / 100, size = T_years, replace = TRUE) # Adults aged per year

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
  
  # 1. Carcass CKMR: Draw Mc_t carcasses from N_spawn_true[t] where C_t are inferred parents
  # rhyper(nn = 1, m = marked, n = unmarked, k = draws)
  Rc_obs[t] <- rhyper(1, m = C_t, n = N_spawn_true[t] - C_t, k = Mc_t)
  
  # 2. Migrating CKMR: Draw Mm_t migrants from N_run_true[t] where C_t are inferred parents
  # (Assumes pre-spawn mortality is independent of reproductive success)
  Rm_obs[t] <- rhyper(1, m = C_t, n = N_run_true[t] - C_t, k = Mm_t)
  
  # 3. Within-season Migrant-to-Carcass MR:
  # Among N_run_true[t] migrants, Mm_t were marked. Carcasses (Mc_t) are a random sample of survivors.
  # Under random pre-spawn mortality, marked proportion in carcasses equals Mm_t / N_run_true[t].
  R_cm_obs[t] <- rhyper(1, m = Mm_t, n = N_run_true[t] - Mm_t, k = Mc_t)
  
  # 4. Observed Age Composition
  if (t > max_age && n_aged[t] > 0) {
    age_obs[t, ] <- as.vector(rmultinom(1, size = n_aged[t], prob = age_props_cal[t, ]))
  }
}

# --- 4. Optional: Inject Missing Years (-9) to Test Stan Missing-Data Logic ---
# Example: Year 5 had no smolt sampling (C = -9), Year 12 had no migrant sampling (Mm = -9), Year 16 had no carcass sampling (Mc = -9)
C_obs[5] <- -9L
Rc_obs[5] <- -9L
Rm_obs[5] <- -9L

Mm_obs[12] <- -9L
Rm_obs[12] <- -9L
R_cm_obs[12] <- -9L

Mc_obs[16] <- -9L
Rc_obs[16] <- -9L
R_cm_obs[16] <- -9L

# --- 5. Package Data List Ready for cmdstanr / rstan ---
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

# Keep ground truth for parameter recovery checks
truth <- list(
  N_run = N_run_true,
  N_spawn = N_spawn_true,
  s = s_true,
  log_alpha = log_alpha,
  beta_scaled = beta_scaled,
  sigma_proc = sigma_proc,
  p_age = p_age
)

str(stan_data)


################################################################################

# library(cmdstanr)
# library(posterior)
# library(tidyverse)

# --- 1. Compile & Fit the Stan Model ---
mod <- cmdstan_model("stan/1sex-drop-simp-ckmr-issm.stan")

fit <- mod$sample(
  data = stan_data,
  parallel_chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.99999,
  max_treedepth = 13
)

# Check sampler diagnostics (divergences, treedepth, E-BFMI)
fit$cmdstan_diagnose()

# --- 2. Check Scalar & Biological Parameter Recovery ---
scalar_vars <- c(
  "log_alpha", "beta_scaled", "sigma_proc",
  "mu_logit_s", "sigma_logit_s",
  "mu_log_init", "sigma_log_init",
  "p_age"
)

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


# --- 3. Extract Time-Series Posteriors (N_run & N_spawn) ---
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
df_spawn <- extract_ts_post(fit, "N_spawn", truth$N_spawn)

# Flag years with missing data (-9) so you can see how the SSM bridges gaps
missing_notes <- 
  tibble(
    year = 1:stan_data$T,
    data_status = case_when(
      stan_data$C == -9 & stan_data$Mm == -9 ~ "No Smolts & No Migrants",
      stan_data$C == -9 ~ "No Smolts",
      stan_data$Mm == -9 ~ "No Migrants",
      stan_data$Mc == -9 ~ "No Carcasses",
      TRUE ~ "Complete Data"))

plot_df <- 
  bind_rows(df_run, df_spawn) %>%
  left_join(missing_notes, by = "year") %>%
  mutate(
    parameter = recode(
      parameter,
      "N_run" = "Migrating Run Abundance (N_run)",
      "N_spawn" = "Spawning Abundance (N_spawn)"),
    covered_95 = true_value >= q025 & true_value <= q975)

cat(sprintf(
  "\n95%% Credible Interval Coverage: %.1f%% (%d / %d state estimates)\n",
  mean(plot_df$covered_95) * 100,
  sum(plot_df$covered_95),
  nrow(plot_df)
))

# --- 4. Plot Posterior Intervals vs. Ground Truth ---
ggplot(plot_df, aes(x = year)) +
  # 95% Credible Interval Ribbon
  geom_ribbon(aes(ymin = q025, ymax = q975), fill = "#2b5c8f", alpha = 0.20) +
  # Posterior Median Line
  geom_line(aes(y = median), color = "#1d3f63", linewidth = 0.9) +
  # True Simulated Abundance Points & Dashed Line
  geom_line(aes(y = true_value), color = "#d95f02", linetype = "dashed", linewidth = 0.7) +
  geom_point(aes(y = true_value, shape = data_status), color = "#d95f02", size = 2.8, stroke = 1, fill = "white") +
  facet_wrap(~ parameter, ncol = 1) +
  scale_shape_manual(
    values = c(
      "Complete Data" = 21,
      "No Smolts" = 22,
      "No Carcasses" = 24,
      "No Migrants" = 25,
      "No Smolts & No Migrants" = 23
    )
  ) +
  scale_x_continuous(n.breaks = 20) +
  labs(
    title = "CKMR State-Space Model: Parameter Recovery",
    subtitle = "Blue line & ribbons = Posterior median and 95% CIs | Orange = True simulated abundance",
    x = Calendar~Year~'('*italic(t)*')',
    y = "Abundance (Number of Fish)",
    shape = "Observation Coverage"
  ) +
  theme_minimal() +
  theme(
    legend.position = "bottom",
    panel.grid.major.x = element_blank(),
    panel.grid.minor.x = element_blank(),
    strip.text = element_text(face = "bold")
  )

################################################################################

# library(bayesplot)
# library(patchwork)

color_scheme_set("brightblue")

# Helper function to run PPCs for a single recapture stream
run_ppc_stream <- function(y_obs, rep_var_name, stream_title, fit_obj) {
  # 1. Filter out missing years (-9)
  valid_idx <- which(y_obs >= 0)
  y_valid <- y_obs[valid_idx]
  
  # 2. Extract draws matrix [iterations x years] and subset to valid years
  yrep_mat <- fit_obj$draws(rep_var_name, format = "draws_matrix")[, valid_idx, drop = FALSE]
  
  # 3. Year-by-year Posterior Predictive Intervals (50% & 90% CIs vs. observed counts)
  p_intervals <- ppc_intervals(
    y = y_valid,
    yrep = yrep_mat,
    x = valid_idx,
    prob = 0.50,
    prob_outer = 0.90
  ) +
    labs(
      title = paste0(stream_title, ": Year-by-Year Fit"),
      subtitle = "Points = Observed | Thick/thin bars = 50% & 90% predictive intervals",
      x = "Calendar Year (t)",
      y = "Recapture / Match Count"
    ) +
    scale_x_continuous(breaks = valid_idx) +
    theme_minimal(base_size = 11) +
    theme(panel.grid.minor = element_blank())
  
  # 4. Total Recaptures Test Statistic (checks overall bias & overdispersion)
  p_stat <- ppc_stat(
    y = y_valid,
    yrep = yrep_mat,
    stat = "sum"
  ) +
    labs(
      title = paste0(stream_title, ": Total Matches"),
      subtitle = "T(y) = sum across valid years",
      x = "Cumulative Matches"
    ) +
    theme_minimal(base_size = 11)
  
  # Combine side-by-side
  p_intervals + p_stat + plot_layout(widths = c(2.2, 1))
}

# --- Generate PPC Panels for All Three Streams ---
ppc_rc <- run_ppc_stream(stan_data$Rc, "Rc_rep", "Carcass CKMR (Rc)", fit)
ppc_rm <- run_ppc_stream(stan_data$Rm, "Rm_rep", "Migrating CKMR (Rm)", fit)
ppc_rcm <- run_ppc_stream(stan_data$R_cm, "Rcm_rep", "Migrant-to-Carcass MR (R_cm)", fit)

# Stack all three rows into a single diagnostic figure
(ppc_rc / ppc_rm / ppc_rcm) +
  plot_annotation(
    title = "CKMR-SSM Posterior Predictive Checks (Observed vs. Replicated Matches)",
    theme = theme(plot.title = element_text(face = "bold", size = 14))
  )


################################################################################
# 
# # --- 1. Dimensions & True Biological Parameters ---
# T_years <- 20
# ages    <- c(3L, 4L, 5L, 6L)
# A       <- length(ages)
# max_age <- max(ages)
# 
# # Ricker & Process Parameters
# log_alpha   <- 1.6
# beta_scaled <- 0.45
# sigma_proc  <- 0.15
# 
# # Initial Run Size & Pre-Spawn Survival
# mu_log_init    <- 8.0
# sigma_log_init <- 0.25
# mu_logit_s     <- 1.5
# sigma_logit_s  <- 0.30
# p_age          <- c(0.12, 0.35, 0.49, 0.04)
# 
# # --- 2. Individual-Level Realism & Sampling Controls ---
# n_smolts_sampled <- 120L   # Smolts genotyped per year (drives endogenous C_t!)
# Mm_target        <- 200L   # Target migrating adults sampled per year
# Mc_target        <- 220L   # Target carcasses sampled per year
# n_aged_target    <- 150L   # Target adults aged per year
# 
# # Reproductive Skew (Dirichlet concentration parameter alpha_fec):
# #   alpha_fec = 100  -> Near-equal fecundity (matches standard hypergeometric assumption)
# #   alpha_fec = 1.0  -> Exponential family sizes (moderate salmonid sweepstakes)
# #   alpha_fec = 0.3  -> Heavy reproductive skew (stress-tests C_t shrinkage & bias)
# alpha_fec <- 1.5
# 
# # Pre-spawn survival selectivity (0 = random mortality; >0 = females survive better)
# fem_surv_offset <- 0.0
# 
# # --- 3. Initialize Storage ---
# N_run_true    <- integer(T_years)
# N_spawn_true  <- integer(T_years)
# s_true        <- numeric(T_years)
# log_R_exp     <- numeric(T_years)
# 
# C_obs    <- integer(T_years)
# Mc_obs   <- integer(T_years)
# Rc_obs   <- integer(T_years)
# Mm_obs   <- integer(T_years)
# Rm_obs   <- integer(T_years)
# R_cm_obs <- integer(T_years)
# age_obs  <- matrix(0L, nrow = T_years, ncol = A)
# 
# # Store full individual tables if you want to inspect pedigrees later
# adult_pedigree <- vector("list", T_years)
# smolt_pedigree <- vector("list", T_years)
# 
# # --- 4. Simulate Year-by-Year Individual Dynamics & Sampling ---
# for (t in 1:T_years) {
#   
#   # A. Determine True Run Size & Individual Ages
#   if (t <= max_age) {
#     N_run_t <- as.integer(round(exp(rnorm(1, mu_log_init, sigma_log_init))))
#     ind_ages <- sample(ages, size = N_run_t, replace = TRUE, prob = p_age)
#   } else {
#     # Expected recruits returning at each age from past brood years
#     cohort_returns <- numeric(A)
#     for (a in 1:A) {
#       brood_yr <- t - ages[a]
#       cohort_returns[a] <- exp(log_R_exp[brood_yr]) * p_age[a]
#     }
#     age_props_t <- cohort_returns / sum(cohort_returns)
#     
#     log_N_run_exp <- log(sum(cohort_returns))
#     N_run_t       <- as.integer(round(exp(rnorm(1, log_N_run_exp, sigma_proc))))
#     ind_ages      <- sample(ages, size = N_run_t, replace = TRUE, prob = age_props_t)
#   }
#   N_run_true[t] <- N_run_t
#   
#   # B. Create Individual Adult Population Table
#   # Assign unique fish IDs, sex (50/50), and individual pre-spawn survival
#   base_logit_s <- rnorm(1, mu_logit_s, sigma_logit_s)
#   sex_vec      <- sample(c("F", "M"), size = N_run_t, replace = TRUE)
#   ind_logit_s  <- base_logit_s + ifelse(sex_vec == "F", fem_surv_offset / 2, -fem_surv_offset / 2)
#   
#   adults <- data.frame(
#     fish_id  = paste0("Y", t, "_A", seq_len(N_run_t)),
#     sex      = sex_vec,
#     age      = ind_ages,
#     survived = rbinom(N_run_t, size = 1, prob = plogis(ind_logit_s)) == 1
#   )
#   
#   # Ensure at least 1 male and 1 female survive to spawn
#   if (sum(adults$survived & adults$sex == "F") == 0) adults$survived[which(adults$sex == "F")[1]] <- TRUE
#   if (sum(adults$survived & adults$sex == "M") == 0) adults$survived[which(adults$sex == "M")[1]] <- TRUE
#   
#   N_spawn_true[t] <- sum(adults$survived)
#   s_true[t]       <- N_spawn_true[t] / N_run_true[t]
#   
#   # Expected Ricker recruits for future years
#   log_R_exp[t] <- log(N_spawn_true[t]) + log_alpha - beta_scaled * (N_spawn_true[t] / 1000.0)
#   
#   # C. Simulate Sampling Events on Actual Individuals
#   # 1. Migrant sampling (before pre-spawn mortality)
#   Mm_t <- min(Mm_target, N_run_t)
#   adults$sampled_mig <- FALSE
#   adults$sampled_mig[sample(seq_len(N_run_t), size = Mm_t, replace = FALSE)] <- TRUE
#   
#   # 2. Carcass sampling (only among fish that survived to spawn!)
#   spawner_idx <- which(adults$survived)
#   Mc_t <- min(Mc_target, length(spawner_idx))
#   adults$sampled_carc <- FALSE
#   adults$sampled_carc[sample(spawner_idx, size = Mc_t, replace = FALSE)] <- TRUE
#   
#   # 3. Age composition sampling (sampled from migrating run for t > max_age)
#   if (t > max_age && n_aged_target > 0) {
#     aged_idx <- sample(seq_len(N_run_t), size = min(n_aged_target, N_run_t), replace = FALSE)
#     age_obs[t, ] <- as.integer(table(factor(adults$age[aged_idx], levels = ages)))
#   }
#   
#   # D. Simulate Reproduction & Smolt Pedigree (Endogenous C_t!)
#   fem_spawners  <- adults[adults$survived & adults$sex == "F", ]
#   male_spawners <- adults[adults$survived & adults$sex == "M", ]
#   
#   # Draw relative individual reproductive weights via Gamma (= Dirichlet weights)
#   w_fem  <- rgamma(nrow(fem_spawners),  shape = alpha_fec, rate = 1)
#   w_male <- rgamma(nrow(male_spawners), shape = alpha_fec, rate = 1)
#   
#   # Assign each sampled smolt a mother and a father from the spawning pool
#   smolts <- data.frame(
#     smolt_id  = paste0("Y", t, "_S", seq_len(n_smolts_sampled)),
#     mother_id = sample(fem_spawners$fish_id,  size = n_smolts_sampled, replace = TRUE, prob = w_fem),
#     father_id = sample(male_spawners$fish_id, size = n_smolts_sampled, replace = TRUE, prob = w_male)
#   )
#   
#   # Inferred unique parents from smolt genotypes (both mothers and fathers)
#   inferred_parents <- unique(c(smolts$mother_id, smolts$father_id))
#   adults$inferred_parent <- adults$fish_id %in% inferred_parents
#   
#   # E. Tally Observed Counts Directly from Individual Overlaps
#   C_obs[t]    <- length(inferred_parents)
#   Mm_obs[t]   <- sum(adults$sampled_mig)
#   Mc_obs[t]   <- sum(adults$sampled_carc)
#   Rc_obs[t]   <- sum(adults$sampled_carc & adults$inferred_parent)
#   Rm_obs[t]   <- sum(adults$sampled_mig  & adults$inferred_parent)
#   R_cm_obs[t] <- sum(adults$sampled_mig  & adults$sampled_carc)
#   
#   adult_pedigree[[t]] <- adults
#   smolt_pedigree[[t]] <- smolts
# }
# 
# # --- 5. Inject Missing Years (-9) to Match Previous Setup ---
# C_obs[5] <- -9L; Rc_obs[5] <- -9L; Rm_obs[5] <- -9L
# Mm_obs[12] <- -9L; Rm_obs[12] <- -9L; R_cm_obs[12] <- -9L
# 
# # --- 6. Package Data for cmdstanr ---
# stan_data <- list(
#   T       = T_years,
#   A       = A,
#   ages    = ages,
#   max_age = max_age,
#   C       = C_obs,
#   Mc      = Mc_obs,
#   Rc      = Rc_obs,
#   Mm      = Mm_obs,
#   Rm      = Rm_obs,
#   R_cm    = R_cm_obs,
#   age_obs = age_obs
# )
# 
# truth <- list(
#   N_run       = N_run_true,
#   N_spawn     = N_spawn_true,
#   s           = s_true,
#   log_alpha   = log_alpha,
#   beta_scaled = beta_scaled,
#   sigma_proc  = sigma_proc,
#   p_age       = p_age
# )
# 
# # Inspect how C_t fluctuates naturally from 120 smolts (max possible = 240 parents)
# print(data.frame(
#   year    = 1:T_years,
#   N_run   = N_run_true,
#   N_spawn = N_spawn_true,
#   C_obs   = C_obs,
#   Rc_obs  = Rc_obs,
#   Rm_obs  = Rm_obs,
#   R_cm    = R_cm_obs
# ))

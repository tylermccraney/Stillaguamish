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

# Check sampler diagnostics (divergences, treedepth, E-BFMI)
fit$cmdstan_diagnose()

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




# Simulation 2: Individual-Based Model / Pedigree Simulation (Misspecification Stress-Test)
# This is a mechanistic, agent-based operating model that simulates individual adult life histories, sex ratios, Dirichlet-multinomial reproductive skew (`alpha_fec`), sex-biased pre-spawn survival (`fem_surv_offset`), and capture across sampling events. It is designed to violate some assumptions of our model (e.g., no sex) so we can get some sense if estimates are robust in real-world settings.    

# 1. Dimensions & true biological parameters
T_years

ages

A

max_age

# Ricker & process parameters
log_alpha

beta_scaled

sigma_proc

# Initial run size & pre-spawn survival
mu_log_init

sigma_log_init

mu_logit_s

sigma_logit_s

p_age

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
fem_surv_offset <- 0.2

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

fit <- mod$sample(
  data = stan_data,
  init = init_fun(stan_data),
  parallel_chains = 4,
  iter_warmup = 1000,
  iter_sampling = 1000,
  adapt_delta = 0.99,
  max_treedepth = 11
)

# Check sampler diagnostics (divergences, treedepth, E-BFMI)
fit$cmdstan_diagnose()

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

# 4. Plot posterior intervals vs. ground truth
plot_post_vs_true(plot_df)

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















#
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

# Wrapper Function to Simulate an Individual-Based Model (IBM) for CKMR
#
# @param n_init Integer. Initial population size.
# @param n_years Integer. Total years to simulate (including burn-in).
# @param burn_in Integer. Years to discard before sampling begins.
# @param survival_rates Numeric vector. Annual survival probabilities (e.g., c(juvenile, adult)).
# @param fecundity Numeric. Mean offspring per reproductive adult per year.
# @param sample_size Integer. Number of individuals sampled per year post burn-in.
# @param lethal_sampling Logical. Whether sampled individuals are removed from the population.
# @param seed Integer (optional). Random seed for reproducibility.
#
# @return A list containing:
#   - `samples`: Data frame of sampled individuals (ID, birth year, sample year, sex, age).
#   - `pedigree`: Full pedigree table (ID, mother_ID, father_ID, birth_year).
#   - `kin_pairs`: Identified Parent-Offspring Pairs (POPs) and Half-Sibling Pairs (HSPs).
#   - `pop_trajectory`: Annual total and adult abundance across the simulation.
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


# make_init_fn <- function(stan_data) {
#   T_yrs <- stan_data$`T`
#   A <- stan_data$A
#   
#   # Compute exact lower bounds matching Stan's transformed data block
#   U_spawn <- numeric(T_yrs)
#   U_mig <- numeric(T_yrs)
#   
#   for (t in seq_len(T_yrs)) {
#     C_t <- stan_data$C[t]
#     Mc_t <- stan_data$Mc[t]
#     Rc_t <- stan_data$Rc[t]
#     Mm_t <- stan_data$Mm[t]
#     Rm_t <- stan_data$Rm[t]
#     Rcm_t <- stan_data$R_cm[t]
#     
#     U_spawn[t] <- if (C_t > 0 && Rc_t >= 0 && Mc_t > 0) (C_t - Rc_t + Mc_t) else 0
#     u_ckmr_mig <- if (C_t > 0 && Rm_t >= 0 && Mm_t > 0) (C_t - Rm_t + Mm_t) else 0
#     u_mr_cm <- if (Rcm_t >= 0 && Mm_t > 0 && Mc_t > 0) (Mm_t - Rcm_t + Mc_t) else 0
#     U_mig[t] <- max(u_ckmr_mig, u_mr_cm)
#   }
#   
#   # Return a function called once per MCMC chain by cmdstanr
#   function(chain_id = 1) {
#     # Target initial N_spawn safely above both U_spawn and U_mig
#     target_spawn <- pmax(1500, U_spawn * 1.5, U_mig * 1.5)
#     mu_spawn_init <- pmax(200, target_spawn - U_spawn) * exp(rnorm(T_yrs, 0, 0.15))
#     
#     # Draw simplex on [0.1, 0.9] scale and normalize
#     p_raw <- c(0.10, 0.40, 0.45, 0.05) * exp(rnorm(A, 0, 0.1))
#     
#     list(
#       log_mu_spawn = log(mu_spawn_init),
#       mu_logit_s = rnorm(1, 2.0, 0.2),
#       sigma_logit_s = runif(1, 0.15, 0.35),
#       z_logit_s = rnorm(T_yrs, 0, 0.2),
#       log_alpha = rnorm(1, 1.5, 0.15),
#       beta_scaled = runif(1, 0.3, 0.6),
#       sigma_proc = runif(1, 0.10, 0.25),
#       mu_log_init = rnorm(1, 8.0, 0.2),
#       sigma_log_init = runif(1, 0.15, 0.30),
#       p_age = p_raw / sum(p_raw)
#     )
#   }
# }


# 4. Execute in parallel & aggregate metrics
raw_results <- future_pmap_dfr(
  design_grid,
  run_one_rep,
  .options = furrr_options(seed = TRUE)
)

saveRDS(object = raw_results, file = "raw-results.Rds")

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
      labels = c("Total Run (N_run)", "Spawners (N_spawn)", "Survival (mu_logit_s)",
                 "Productivity (log_alpha)", "Density Dep. (beta)", "Process SD (sigma_proc)", "Age Comp (p_age)")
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

# BUSINESS SCIENCE UNIVERSITY
# DS4B 203-R: TIME SERIES FORECASTING FOR BUSINESS
# MODULE: HYPERPARAMETER TUNING 

# SPECIAL REQUIREMENTS:
# - Parallel Processing: Requires development versions of:
#   tune, recipes, workflows, modeltime, and timetk

# GOAL: Tune Models that Generalize Better

# OBJECTIVES ----
# - Sequential (e.g. ARIMA, ETS, TBATS) vs Non-Sequential Algorithms (e.g. Prophet, ML)
# - Cross-Validation Workflow - K-FOLD vs TSCV
# - Hyperparameter tuning with Prophet Boost
# - Parallel Processing with doFuture for 3X-5X Speedup


# LIBRARIES & SETUP ----

# Time Series ML
library(tidymodels)
library(modeltime)
library(rules)

# Timing & Parallel Processing
library(tictoc)
library(future)
library(doFuture)

# Core 
library(plotly)
library(tidyverse)
library(lubridate)
library(timetk)


# DATA ----

artifacts_list    <- read_rds("00_models/feature_engineering_artifacts_list.rds") 
data_prepared_tbl <- artifacts_list$data$data_prepared_tbl 
data_prepared_tbl


# MODELS ----

source("00_scripts/01_calibrate_and_plot.R")

calibration_ml_tbl      <- read_rds("00_models/machine_learning_calibration_tbl.rds")
calibration_boosted_tbl <- read_rds("00_models/calibration_tbl_boosted_models.rds")
calibration_ets_tbl     <- read_rds("00_models/calibration_tbl_ets_tbats.rds")

# TRAIN / TEST SPLITS ----

splits <- time_series_split(data_prepared_tbl, assess = "8 weeks", cumulative = TRUE)

splits %>%
    tk_time_series_cv_plan() %>%
    plot_time_series_cv_plan(optin_time, optins_trans)


# 1.0 REVIEW  ----

# * Combine Tables ----

calibration_ml_tbl
calibration_boosted_tbl
calibration_ets_tbl

model_tbl <- combine_modeltime_tables(
    calibration_ml_tbl,
    calibration_boosted_tbl,
    calibration_ets_tbl
)

# * Review Accuracy ----

calibration_tbl <- model_tbl %>% modeltime_calibrate(testing(splits))

calibration_tbl %>% 
    modeltime_accuracy() %>% 
    
    # To view all models vertically us defaultPageSize = 30
    table_modeltime_accuracy(defaultPageSize = 30, bordered = TRUE, resizable = TRUE )

# [SEQUENTIAL MODEL] ----
# 2.0 NNETAR  ----
# - Sequential Model Definition: 
#   - Creates Lags internally
#   - [IMPORTANT DIFFERENTIATION]: Predicts next H observations
#   - All data must be sequential
#   - Cannot use K-Fold Cross Validation / Must use Time Series Cross Validation
# - Examples of Sequential Models:
#   - ARIMA
#   - Exponential Smoothing
#   - NNETAR
#   - Any algorithm from the forecast package

# * Extract Fitted Model ----

wflw_fit_nnetar <- calibration_tbl %>% 
    pluck_modeltime_model(19)

wflw_fit_nnetar

# * Cross Validation Plan (TSCV) -----
# - Time Series Cross Validation

?time_series_cv

resamples_tscv_lag <- time_series_cv(
    # Use drop_na to remove missing values from training data
    data = training(splits) %>% drop_na(),
    cumulative = TRUE,  # Training sample grows while test data is static/fixed
    assess = "8 weeks", # This equals our forecast horizon
    skip = "4 weeks",   # Number of weeks to jump over between slices
    slice_limit = 6     # Number of slices to return (cross validation sets)
)

resamples_tscv_lag %>% 
    tk_time_series_cv_plan() %>% 
    plot_time_series_cv_plan(optin_time, optins_trans)

# * Recipe ----

wflw_fit_nnetar %>% pull_workflow_preprocessor()

# View recipe
wflw_fit_nnetar %>% pull_workflow_preprocessor() %>% prep() %>% juice() %>% glimpse()

# Update the recipe by removing NA values in the lag columns
recipe_spec_3_lag_date <- wflw_fit_nnetar %>% 
    pull_workflow_preprocessor() %>% 
    step_naomit(starts_with("lag"))

recipe_spec_3_lag_date %>% prep() %>% juice() %>% glimpse()

# * Model Spec ----

# Review parameters of the model
wflw_fit_nnetar %>% pull_workflow_spec()

model_spec_nnetar <- nnetar_reg(
    seasonal_period = 7, # weekly dataset
    non_seasonal_ar = tune(id = "non_seasonal_ar"),
    seasonal_ar     = tune(), # without an id specified tuning process looks for column that matches parameter name
    hidden_units    = tune(),
    num_networks    = 10,     # Parameters that have little impact on model should be retained as such (constant)
    penalty         = tune(),
    epochs          = 50
) %>% 
    set_engine("nnetar")

# * Grid Spec ----
# - Random Process 

# View parameters for tuning
parameters(model_spec_nnetar)

# Updated Version of Viewing parameters for tuning
hardhat::extract_parameter_set_dials(model_spec_nnetar)

set.seed(123)
grid_random(parameters(model_spec_nnetar), size = 10)

# How are the random values generated? This comes from modeltime package
# and dial functions that have default values for each parameter

modeltime::non_seasonal_ar()

modeltime::seasonal_ar()

modeltime::non_seasonal_differences()

dials::hidden_units()

dials::penalty()

# Penalty is a transformed value of log 10. starts from (-10, 0).
# therefore actual values are from 10^-10 = 1e-10 and 10^0 = 1 

# sample some values
dials::penalty() %>% value_sample(5)


# Round 1

# Latin Hypercube Sampling optimizes hyperparameter space coverage
# to avoid clusters of parameter across parameter  the hyperplane

?grid_latin_hypercube()

set.seed(123)
grid_spec_nnetar_1 <- grid_latin_hypercube(
    parameters(model_spec_nnetar),
    size = 15  # number of parameter value combinations returned
)

# Round 2

set.seed(123)
grid_spec_nnetar_2 <- grid_latin_hypercube(
    non_seasonal_ar(range = c(1, 3)),
    seasonal_ar(range = c(2, 2)),
    hidden_units(range = c(2, 5)),
    penalty(range = c(-4.8, -2.9), trans = scales::log10_trans()),
    size = 15
)


# * Tune ----
# - Expensive Operation
# - Parallel Processing is essential

?tune_grid

# Workflow - Tuning

# This workflow is untrained since we have not fitted it
wflw_tune_nnetar <- wflw_fit_nnetar %>% 
    update_recipe(recipe_spec_3_lag_date) %>% 
    update_model(model_spec_nnetar)  # Update model with tuning parameters

# Run Tune Grid (Expensive Operation) 


# ** Setup Parallel Processing ----

registerDoFuture()

?plan


# Use availableCores instead of detectCores
n_cores <- availableCores()

plan(
    strategy = cluster,
    workers  = parallel::makeCluster(n_cores)
)

# ** TSCV Cross Validation ----

# Round 1

tic()
set.seed(123)
tune_results_nnetar_1 <- wflw_tune_nnetar %>% 
    tune_grid(
        resamples = resamples_tscv_lag,
        grid      = grid_spec_nnetar_1,
        metrics   = default_forecast_accuracy_metric_set(),
        control   = control_grid(verbose = TRUE, save_pred = TRUE)
    )
toc()

# Show Results

tune_results_nnetar_1

tune_results_nnetar_1 %>% show_best(metric = "rmse", n = Inf)

# Visualize Results

g <- tune_results_nnetar_1 %>% 
    autoplot() + 
    geom_smooth(se = FALSE)

ggplotly(g)


# Round 2

tic()
set.seed(123)
tune_results_nnetar_2 <- wflw_tune_nnetar %>% 
    tune_grid(
        resamples = resamples_tscv_lag,
        grid      = grid_spec_nnetar_2,
        metrics   = default_forecast_accuracy_metric_set(),
        control   = control_grid(verbose = TRUE, save_pred = TRUE)
    )
toc()


# ** Reset Sequential Plan ----

plan(strategy = sequential)

# Show Results

tune_results_nnetar_2

tune_results_nnetar_2 %>% show_best(metric = "rmse", n = Inf)

# Visualize Results

g <- tune_results_nnetar_2 %>% 
    autoplot() + 
    geom_smooth(se = FALSE)

ggplotly(g)

# * Retrain & Assess -----

set.seed(123)
wflw_fit_nnetar_tscv <- wflw_tune_nnetar %>% 
    finalize_workflow(
        tune_results_nnetar_2 %>% 
            show_best(metric = "rmse", n = Inf) %>% 
            slice(1)
    ) %>% 
    fit(training(splits))

calibrate_and_plot(
    wflw_fit_nnetar_tscv
)


# [NON-SEQUENTIAL] ----
# 3.0 PROPHET BOOST   -----
# - Non-Sequential Model:
#   - Uses date features
#   - Lags Created * Externally * (We Provide)
#   - Spline can be modeled with random missing observations
#   - Therefore can be Tuned using K-Fold Cross Validation
#   - IMPORTANT: Experiment to see which gives better results
# - Other Examples:
#   - Machine Learning Algorithms that use Calendar Features (e.g. GLMNet, XGBoost)
#   - Prophet
# - IMPORTANT: Can use time_series_cv() or vfold_cv(). Usually better performance with vfold_cv().


# * Extract Fitted Model ----

wflw_fit_prophet_boost <- calibration_tbl %>% 
    pluck_modeltime_model(21)

# * Cross Validation Plans (K-Fold) ----
# - Prophet is a non-sequential model. We can randomize time observations.
# - K-Fold is OK
# - Should set.seed() because random process

set.seed(123)
resamples_kfold <- vfold_cv(
    training(splits),
    v = 10
)

resamples_kfold %>% 
    tk_time_series_cv_plan() %>% 
    plot_time_series_cv_plan(optin_time, optins_trans, .facet_ncol = 2)

# * Recipe Spec ----

wflw_fit_prophet_boost %>% pull_workflow_preprocessor() %>% 
    prep() %>% juice() %>% glimpse()

# * Model Spec ----

wflw_fit_prophet_boost %>% pull_workflow_spec()

model_spec_prophet_boost <- prophet_boost(
    changepoint_num    = 25,
    changepoint_range  = 0.8,
    seasonality_yearly = FALSE,
    seasonality_weekly = FALSE,
    seasonality_daily  = FALSE,
    
    mtry               = tune(),
    trees              = 100,
    min_n              = tune(),
    tree_depth         = tune(),
    learn_rate         = tune(),
    loss_reduction     = tune()
) %>% 
    set_engine("prophet_xgboost")


# * Grid Spec ----

# ** Round 1 ----

# Need to update mtry which is the number of features, Its range is
# from 1 to max number of features

set.seed(123)
grid_spec_prophet_boost_1 <- grid_latin_hypercube(
    parameters(model_spec_prophet_boost) %>% 
    update(
        mtry = mtry(range = c(1, 65))
    ),
    size = 15
)

grid_spec_prophet_boost_1


# ** Round 2 ----

# From the tune results graph, learning rate is the most dominant 
# parameter as it reduces sharply. Tune this first before other parameters 
# in the 3rd round

set.seed(123)
grid_spec_prophet_boost_2 <- grid_latin_hypercube(
    mtry(range = c(1, 65)),
    min_n(),
    tree_depth(),
    learn_rate(range = c(-2.0, -1.0)),
    loss_reduction(),
    
    size = 15
)

grid_spec_prophet_boost_2

# ** Round 3 ----

# With the dominant parameter out of the way, the other parameters 
# now show their true form. Modify the results from round 2 accordingly

set.seed(123)
grid_spec_prophet_boost_3 <- grid_latin_hypercube(
    mtry(range = c(60, 70)),
    min_n(range = c(3, 15)),
    tree_depth(range = c(5, 10)),
    learn_rate(range = c(-2.0, -1.0)),
    loss_reduction(),
    
    size = 15
)

grid_spec_prophet_boost_3

# * Tune ----

# ** Setup Parallel Processing ----

registerDoFuture()

n_cores <- parallel::detectCores()

plan(
    strategy = cluster,
    workers  = parallel::makeCluster(n_cores)
)


# ** K-Fold Cross Validation ----


grid <- grid_spec_prophet_boost_3

tic()
set.seed(123)
tune_results_prophet_kfold <- wflw_fit_prophet_boost %>% 
    update_model(model_spec_prophet_boost) %>% 
    
    tune_grid(
        resamples = resamples_kfold,
        grid      = grid,
        metrics   = default_forecast_accuracy_metric_set(),
        control   = control_grid(verbose = FALSE, save_pred = TRUE)
    )
    
toc()

# ** Reset Sequential Plan ----

plan(strategy = sequential)

# Show Best

tune_results_prophet_kfold %>% 
    show_best(metric = "rsq", n = Inf) 

# Visualize

g <- tune_results_prophet_kfold %>% 
    autoplot() +
    geom_smooth(se = FALSE)

ggplotly(g)

# * Retrain & Assess ----

set.seed(123)
wflw_fit_prophet_boost_kfold_rmse <- wflw_fit_prophet_boost %>% 
    update_model(model_spec_prophet_boost) %>% 
    finalize_workflow(
        tune_results_prophet_kfold %>% 
            show_best(metric = "rmse") %>% 
            slice(1)
    ) %>% 
    fit(training(splits))

set.seed(123)
wflw_fit_prophet_boost_kfold_rsq <- wflw_fit_prophet_boost %>% 
    update_model(model_spec_prophet_boost) %>% 
    finalize_workflow(
        tune_results_prophet_kfold %>% 
            show_best(metric = "rsq") %>% 
            slice(1)
    ) %>% 
    fit(training(splits))
    
calibrate_and_plot(
    wflw_fit_prophet_boost_kfold_rmse,
    wflw_fit_prophet_boost_kfold_rsq
)



# 4.0 SAVE ARTIFACTS ----

set.seed(123)
calibration_tbl <- modeltime_table(
    wflw_fit_nnetar_tscv,
    wflw_fit_prophet_boost_kfold_rmse,
    wflw_fit_prophet_boost_kfold_rsq
) %>% 
    modeltime_calibrate(testing(splits))

calibration_tbl %>% 
    write_rds("00_models/calibration_tbl_hyperparameter_tuning.rds")


calibration_tbl %>% modeltime_accuracy()

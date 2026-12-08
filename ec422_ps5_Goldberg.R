library(tidyverse)
library(fpp3)
library(glmnet)
library(ranger)
library(xgboost)
library(fredr)
library(pROC)

fm <- read_csv("data/fredmd_transformed (1).csv", show_col_types = FALSE)
dim(fm)

fm_u <- fm |>
  mutate(y_next = lead(UNRATE)) |>     # next month's change in the unemployment rate
  filter(!is.na(y_next))

X <- fm_u |> select(-date, -y_next) |> as.matrix()   # predictors: all series this month
y <- fm_u$y_next                                     # target: next month's change

train <- fm_u$date < as.Date("1979-12-01")                                     # 1960-1979
val   <- fm_u$date >= as.Date("1979-12-01") & fm_u$date < as.Date("1989-12-01") # 1980-1989

X_train <- X[train, ]
y_train <- y[train]
X_val   <- X[val, ]
y_val   <- y[val]


mean(y_train)
mean(y_val)
##Git commit 

grid <- 10^seq(2, -3, length.out = 60)

fit_lasso <- glmnet(X_train, y_train, alpha = 1, lambda = grid)
fit_ridge <- glmnet(X_train, y_train, alpha = 0, lambda = grid)

validation <- bind_rows(
  tibble(method = "Lasso", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_lasso, X_val))^2))),
  tibble(method = "Ridge", lambda = grid,
         rmse = sqrt(colMeans((y_val - predict(fit_ridge, X_val))^2))))

ggplot(validation, aes(lambda, rmse, color = method)) +
  geom_line() +
  scale_x_log10() +
  labs(title = "Validation RMSE, 1980-1989",
       x = "lambda (log scale)", y = "RMSE", color = NULL) +
  theme_minimal()

lam_lasso <- grid[which.min(validation$rmse[validation$method == "Lasso"])]
lam_ridge <- grid[which.min(validation$rmse[validation$method == "Ridge"])]
c(lasso = lam_lasso, ridge = lam_ridge)
##The lasso chose 0.01263848 for its lambda. The ridge chose 0.28683168. When lamda is small the 
##rmse is normally low. When lamda is larger th
##e rmse climbs up to around 0.20. The ends of 
##the plot forecast poorly because the extreme lambdas are negativley impacting the forecast
##s because they are too extreme."

first <- fm_u$date < as.Date("1989-12-01")
b <- coef(glmnet(X[first, ], y[first], alpha = 1, lambda = grid), s = lam_lasso)

kept <- tibble(series = rownames(b), beta = b[, 1]) |>
  filter(series != "(Intercept)", beta != 0) |>
  arrange(desc(abs(beta)))

kept
nrow(kept)
## Commit

origins <- which(fm_u$date >= as.Date("1989-12-01"))
own <- X[, "UNRATE"]           # this month's change in unemployment, for the AR(1)

e_ar <- e_ridge <- e_lasso <- n_kept <- numeric(length(origins))
for (j in seq_along(origins)) {
  T <- origins[j]
  tr <- 1:(T - 1)               # rows in this training sample
  e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
  f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
  f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
  e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam_ridge)
  e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam_lasso)
  n_kept[j] <- sum(coef(f_l, s = lam_lasso)[-1] != 0)
}

unrate_results <- tibble(
  Model = c("AR(1)", "Ridge", "Lasso"),
  RMSE = sqrt(c(mean(e_ar^2), mean(e_ridge^2), mean(e_lasso^2))),
  MAE = c(mean(abs(e_ar)), mean(abs(e_ridge)), mean(abs(e_lasso))))
unrate_results
table(unrate_results)
# There are 348 forecasts in this horse race. The Lasso forecasts the best, it reduces the RMSE by about 10-11% compared to the AR(1).
forecast::dm.test(e_ar, e_lasso, h = 1, power = 2)
# The Diebold-Mariano test shows that we reject the null of equal forecast accuracy at the 5% level.
plot_df <- data.frame(
  date   = fm_u$date[origins])
n_kept = n_kept

ggplot(plot_df, aes(x = date, y = n_kept)) +
  geom_line() +
  labs(x = "Time", y = "predictors kept over time") +
  theme_minimal()
# The lasso does not keep the same number of predictors over time. This tells us that the lasso's choice of predictors is not stable over time.

penalized_race <- function(target) {
  d <- fm |> mutate(y_next = lead(.data[[target]])) |> filter(!is.na(y_next))
  X <- d |> select(-date, -y_next) |> as.matrix()
  y <- d$y_next
  own <- X[, target]
  train <- d$date < as.Date("1979-12-01")
  val   <- d$date >= as.Date("1979-12-01") & d$date < as.Date("1989-12-01")
  lam <- c(ridge = 0, lasso = 1) |>            # choose lambda on the validation sample
    map_dbl(function(a) {
      f <- glmnet(X[train, ], y[train], alpha = a, lambda = grid)
      grid[which.min(colMeans((y[val] - predict(f, X[val, ]))^2))]
    })
  origins <- which(d$date >= as.Date("1989-12-01"))
  e_ar <- e_ridge <- e_lasso <- numeric(length(origins))
  for (j in seq_along(origins)) {
    T <- origins[j]
    tr <- 1:(T - 1)
    e_ar[j] <- y[T] - sum(coef(lm(y[tr] ~ own[tr])) * c(1, own[T]))
    f_r <- glmnet(X[tr, ], y[tr], alpha = 0, lambda = grid)
    f_l <- glmnet(X[tr, ], y[tr], alpha = 1, lambda = grid)
    e_ridge[j] <- y[T] - predict(f_r, X[T, ], s = lam["ridge"])
    e_lasso[j] <- y[T] - predict(f_l, X[T, ], s = lam["lasso"])
  }
  tibble(target,
         RMSE_AR = sqrt(mean(e_ar^2)),
         RMSE_ridge = sqrt(mean(e_ridge^2)),
         RMSE_lasso = sqrt(mean(e_lasso^2)))
}

penalized_race("UNRATE")    # should match your results in 2.4
penalized_race("HOUST")

# Lasso does much better for housing starts. Ridge doesn't do well for the housing starts because it is not able to select the small number of predictors. Ridge works well for predicting unemployment because each predictor matters a little so putting a little bit of weight on each lowers the RMSE

elec <- vic_elec |>
  index_by(Date = as_date(Time)) |>
  summarise(Peak = max(Demand) / 1e3,          # peak half-hourly demand (GW)
            Temp = max(Temperature),           # daily max temperature (C)
            Holiday = any(Holiday)) |>
  mutate(Day = wday(Date, label = TRUE),       # day of the week
         Lag1 = lag(Peak, 1),                  # yesterday's peak
         Lag7 = lag(Peak, 7),                  # peak one week ago
         TempLag1 = lag(Temp, 1)) |>           # yesterday's max temperature
  filter(!is.na(Lag7)) |>
  as_tibble()

ggplot(elec, aes(x = Peak, y = Temp)) +
  geom_point() +
  labs ( 
   title = "Peak GW demand against temp",
   x = "Peak GW demanded",
   y = "Temperature")
# Hourly demand in GW is high when temps are high or low. Electricity is peaking for low and high temps. This is why the graph has the c shape.

features <- c("Day", "Holiday", "Temp", "Lag1", "Lag7")

fit_xgb <- function(d, depth, eta, rounds) {
  xgboost(x = d[features], y = d$Peak, nrounds = rounds, max_depth = depth,
          learning_rate = eta, nthreads = 1, seed = 422)
}

tr <- filter(elec, year(Date) == 2012)
va <- filter(elec, year(Date) == 2013)

xgb_grid <- expand_grid(depth = c(2, 4, 6), eta = c(0.05, 0.3), rounds = c(100, 500))
xgb_grid$val_rmse <- NA
for (i in 1:nrow(xgb_grid)) {
  m <- fit_xgb(tr, xgb_grid$depth[i], xgb_grid$eta[i], xgb_grid$rounds[i])
  xgb_grid$val_rmse[i] <- sqrt(mean((va$Peak - predict(m, va[features]))^2))
}
xgb_grid <- arrange(xgb_grid, val_rmse)
xgb_grid
best <- xgb_grid[1, ]
#The tuning parameter tries combinations of three depths, eta at 0.05 and 0.3, and rounds of 100 and 500. The combination with the lowest RMSE uses a depth of 2 branches , and eta of 0.3, with 100 rounds. Typically the shallow trees do better.

test_dates <- elec$Date[year(elec$Date) == 2014]
refit_dates <- test_dates[seq(1, length(test_dates), by = 28)]

elec_fc <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_lin  <- lm(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train)
  m_quad <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + Lag1 + Lag7, data = train)
  m_rf   <- ranger(Peak ~ Day + Holiday + Temp + Lag1 + Lag7, data = train, seed = 422)
  m_xgb  <- fit_xgb(train, best$depth, best$eta, best$rounds)
  elec_fc <- bind_rows(elec_fc, tibble(
    Date = test$Date, Actual = test$Peak,
    srw = test$Lag7,
    linear = predict(m_lin, test),
    quadratic = predict(m_quad, test),
    forest = predict(m_rf, test)$predictions,
    boosting = predict(m_xgb, test[features])))
}

elec_accuracy <- function(fc) {
  fc |>
    pivot_longer(-c(Date, Actual), names_to = "Model", values_to = "Forecast") |>
    group_by(Model) |>
    summarise(RMSE = sqrt(mean((Actual - Forecast)^2)),
              MAE = mean(abs(Actual - Forecast))) |>
    arrange(RMSE)
}
elec_accuracy(elec_fc)
table(elec_accuracy(elec_fc))
# Boosting does the best followed by quadratic, forest, linear, and srw. Our results in class for total daily demand also forecasted the best with boosting.

max(elec$Peak[year(elec$Date) <= 2013])
elec_fc |> filter(Actual > max(elec$Peak[year(elec$Date) <= 2013]))
# We would expect the forecast and boosting regression to more acuratley map the data compared to the regression with temp squared. As long as we don't overfit the data with too large of a tree, our boosting with a tuning paraemter should pull the data in to fit the regression. A grid operator would want to forecast with boosting and trees to predict GW demanded better days in advance.

features2 <- c(features, "TempLag1")       # add yesterday's temperature

elec_fc2 <- NULL
for (k in seq_along(refit_dates)) {
  start <- refit_dates[k]
  end <- if (k < length(refit_dates)) refit_dates[k + 1] - 1 else max(elec$Date)
  train <- filter(elec, Date < start)
  test <- filter(elec, Date >= start, Date <= end)
  m_quad2 <- lm(Peak ~ Day + Holiday + Temp + I(Temp^2) + TempLag1 + I(TempLag1^2) +
                  Lag1 + Lag7, data = train)
  m_xgb2 <- xgboost(x = train[features2], y = train$Peak, nrounds = best$rounds,
                    max_depth = best$depth, learning_rate = best$eta,
                    nthreads = 1, seed = 422)
  elec_fc2 <- bind_rows(elec_fc2, tibble(
    Date = test$Date, Actual = test$Peak,
    quadratic_templag = predict(m_quad2, test),
    boosting_templag = predict(m_xgb2, test[features2])))
}
elec_accuracy(elec_fc2)

# Adding the temp lag to the quadratic and boosted helps lower both the RMSE and MAE. The Quadratic temp lag model is now the best overall. This tells us that building better features is more important than adding more to make the model "fancier."

ids <- c("USREC", "GS10", "TB3MS", "UNRATE")
rec_raw <- map(ids, \(id) fredr(series_id = id) |>
                 select(date, value) |>
                 rename(!!id := value)) |>
  reduce(inner_join, by = "date")
write_csv(rec_raw, "data/recession_data.csv")

rec_raw <- read_csv("data/recession_data.csv", show_col_types = FALSE)

rec_race <- function(h) {
  d <- rec_raw |>
    mutate(term = GS10 - TB3MS,                    # term spread
           dunemp = UNRATE - lag(UNRATE, 3),       # 3-month change in unemployment
           rec_h = lead(USREC, h)) |>              # recession h months later
    filter(date >= as.Date("1954-01-01"),
           date <= as.Date("2024-12-01") - months(h))
  first <- which(d$date == as.Date("1979-12-01"))
  out <- NULL
  for (o in first:nrow(d)) {
    train <- d[1:(o - h), ]                        # outcomes known by month o
    m_term <- glm(rec_h ~ term, family = binomial, data = train)
    m_unemp <- glm(rec_h ~ dunemp, family = binomial, data = train)
    m_both <- glm(rec_h ~ term + dunemp, family = binomial, data = train)
    m_rf <- ranger(factor(rec_h) ~ term + dunemp, data = train,
                   probability = TRUE, num.trees = 500)
    out <- bind_rows(out, tibble(
      origin = d$date[o],
      target = d$date[o] + months(h),
      y = d$rec_h[o],
      bench = mean(train$rec_h),
      logit_term = predict(m_term, d[o, ], type = "response"),
      logit_unemp = predict(m_unemp, d[o, ], type = "response"),
      logit_both = predict(m_both, d[o, ], type = "response"),
      forest = predict(m_rf, d[o, ])$predictions[, "1"]))
  }
  out
}

set.seed(422)
rec_fc_3 <- rec_race(3)
set.seed(422)
rec_fc_12 <- rec_race(12)
saveRDS(rec_fc_3, "results/rec_fc_3.rds")
saveRDS(rec_fc_12, "results/rec_fc_12.rds")


score <- function(fc) {
  fc |>
    pivot_longer(bench:forest, names_to = "Model", values_to = "p") |>
    group_by(Model) |>
    summarise(Brier = mean((y - p)^2),
              AUC = as.numeric(auc(y, p, quiet = TRUE)))
}
score(rec_fc_3)
score(rec_fc_12)
# The Logit Unemp predictor works the best at h = 3. The logit term predictor works best at h = 12. Neither beats the benchmark's Brier score at both horizons. The reason behind this is that the unemployment rate at the longer horizon is harder to predict. The forest is slightly worse than the logit for unemployment but beats out the term in horizon = 3. The forest beats out the logit for unemployment but loses to the term in h = 12.
# The number of recessions in the sample is 113. Machine learning might have trouble finding predictors for the small number of recessions compared to non.

rec_fc_3 |>
  ggplot(aes(target)) +
  geom_area(aes(y = y), fill = "grey85") +
  geom_line(aes(y = logit_unemp), color = "#D55E00") +
  labs(title = "Probability of Recession in Three Months, Logit with Unemployment Change",
       x = "Month being forecast", y = "Probability") +
  theme_minimal()
# The forecast does not give much warning prior to a recession. The probability spikes as the recessions are happening. Using this model would not help a policymaker trying to forecast recessions if the forecasts are not forecasting early enough to give warning of a recession.

roc_3 <- roc(rec_fc_3$y, rec_fc_3$logit_unemp, quiet = TRUE)
plot(roc_3, legacy.axes = TRUE)

rec_fc_3 |>
  mutate(bin = cut(logit_unemp, c(0, 0.1, 0.2, 0.4, 1))) |>
  group_by(bin) |>
  summarise(months = n(),
            avg_forecast = mean(logit_unemp),
            share_recession = mean(y)) |>
  print(width = Inf)

# We are overconfident in the first bin, well calibrated in the second, underconfident in the 3rd, and overconfident in the 4th.

rec_fc_3 |>
  summarise(TPR = mean(logit_unemp[y == 1] > 0.25),
            FPR = mean(logit_unemp[y == 0] > 0.25))
# The true positive results tells us that the average for each month that is predicted a recession and there actually being one is 49.1%. It says the same for a false positive being 5.82%. If a missed recession is much more costly the manufacturer should raise the threshhold. The manufacturer wants to be more conservative and cautious. Therefore raising the threshold would do this.  
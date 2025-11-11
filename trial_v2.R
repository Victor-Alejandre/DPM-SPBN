
for (i in 1:20) {
  cat("Running iteration", i, "\n")
  set.seed(i)
  
  nrec <- 5000
  data <- matrix(NA, nrow = nrec, ncol = 4)
  
  for (j in 1:nrec) {
    x1 <- rnorm(1, mean = 0, sd = 1)
    data[j, 1] <- x1
    
    u1 <- runif(1)
    if (u1 <= 1/3) {
      x2 <- x1^2 + rnorm(1, 0, 0.5)
    } else if (u1 <= 2/3) {
      x2 <- x1 + rnorm(1, 0, 0.5)
    } else {
      x2 <- -x1^2 + rnorm(1, 0, 0.5)
    }
    data[j, 2] <- x2
    
    x3 <- 1 + 0.5 * x2 / 10 - 0.01 * x1 + rnorm(1, 0, 1)
    data[j, 3] <- x3
    
    eta <- 1 / (1 + exp(-(0.3 * x2 + 0.1 * x1)))
    w1 <- eta / 3
    w2 <- 2 * eta / 3
    w3 <- eta
    w4 <- 1 - eta
    
    u2 <- runif(1)
    if (u2 <= w1) {
      y <- x2 + 0.1 * x1 + rnorm(1, 0, 0.5)
    } else if (u2 <= w2) {
      y <- -x2 + 0.1 * x3 + rnorm(1, 0, 0.5)
    } else if (u2 <= w3) {
      y <- (x2^2 + 0.5 * x1 * x3) / 100 + rnorm(1, 0, 0.5)
    } else {
      y <- -(x2^2 + 0.5 * x1 * x3) / 100 + rnorm(1, 0, 0.5)
    }
    data[j, 4] <- y
  }
  
  colnames(data) <- c("x1", "x2", "x3", "y")
  df <- as.data.frame(data)
  write.csv(df, sprintf("C:/Users/victor_alejandre/PycharmProjects/DP_trial/xy_data_complex_%d_5000.csv", i), row.names = FALSE)
  
  # Prior and MCMC setup
  wbar <- colMeans(df)
  wcov <- var(df)
  prior <- list(
    a0 = 10,
    b0 = 1,
    nu1 = 4,
    nu2 = 4,
    s2 = 0.5 * wcov,
    m2 = wbar,
    psiinv2 = 2 * solve(wcov),
    tau1 = 6.01,
    tau2 = 3.01
  )
  mcmc <- list(nburn = 5000, nsave = 5000, nskip = 3, ndisplay = 1000)
  
  # Prediction grid
  set.seed(123 + i)
  x1_pred <- rnorm(51, mean = 0, sd = 2)
  x2_pred <- x3_pred <- numeric(51)
  
  for (k in 1:51) {
    x1 <- x1_pred[k]
    
    u1 <- runif(1)
    if (u1 <= 1/3) {
      x2_pred[k] <- x1^2 + rnorm(1, 0, 0.5)
    } else if (u1 <= 2/3) {
      x2_pred[k] <- x1 + rnorm(1, 0, 0.5)
    } else {
      x2_pred[k] <- -x1^2 + rnorm(1, 0, 0.5)
    }
    
    x3_pred[k] <- 1 + 0.5 * x2_pred[k] / 10 - 0.01 * x1 + rnorm(1, 0, 1)
  }
  
  xpred <- cbind(x1_pred, x2_pred, x3_pred)
  xpred_df <- data.frame(x1 = x1_pred, x2 = x2_pred, x3 = x3_pred)
  write.csv(xpred_df, sprintf("xpred_complex_%d_150.csv", i), row.names = FALSE)
  
  x <- as.matrix(df[, c("x1", "x2", "x3")])
  y <- df$y
  
  # Fit model with error handling
  fit_result <- tryCatch({
    fit <- DPcdensity(
      y = y,
      x = x,
      xpred = xpred,
      ngrid = 100,
      compute.band = TRUE,
      type.band = "HPD",
      prior = prior,
      mcmc = mcmc,
      state = NULL,
      status = TRUE
    )
    
    
    predicted_densities <- lapply(1:nrow(fit$densp.m), function(idx) {
      data.frame(
        y = fit$grid,
        f_hat = fit$densp.m[idx, ],
        lower = fit$densp.l[idx, ],
        upper = fit$densp.h[idx, ],
        x1 = xpred[idx, 1],
        x2 = xpred[idx, 2],
        x3 = xpred[idx, 3]
      )
    })
    
    predicted_df <- do.call(rbind, predicted_densities)
    write.csv(predicted_df, sprintf("C:/Users/victor_alejandre/PycharmProjects/DP_trial/predicted_conditional_densities_complex_%d_5000.csv", i), row.names = FALSE)
    print(fit$state$ncluster)
    TRUE
  }, error = function(e) {
    cat(sprintf("Error in iteration %d: %s\n", i, e$message))
    FALSE
  })
  
  if (!fit_result) next
}






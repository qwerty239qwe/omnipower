# Regenerate moderated_*.csv: Rscript reference/moderated_t.R  (from the package root)
# 5 cases then 5 controls. Constant rows are left out before fitting: limma would otherwise
# let them distort every other row.
suppressPackageStartupMessages(library(limma))
set.seed(42)
sds <- list(varied = exp(rnorm(200, 0, .6)), equal = rep(1, 200), constant = exp(rnorm(200, 0, .6)))
design <- cbind(1, rep(1:0, each = 5))
for (name in names(sds)) {
  x <- matrix(rnorm(2000), 200) * sds[[name]]
  if (name == "equal") {  # rescale rows to nearly equal variances, so the prior df is infinite
    f <- lmFit(x, design); x <- x / f$sigma * sqrt(1 + (1:200) / 1000) }
  x[1:20, 1:5] <- x[1:20, 1:5] + 2
  keep <- rep(TRUE, 200)
  if (name == "constant") { x[7, ] <- 0; keep[7] <- FALSE }
  fit <- eBayes(lmFit(x[keep, ], design))
  p <- rep(1, 200); p[keep] <- fit$p.value[, 2]
  cat(name, "prior df", fit$df.prior, "\n")
  out <- cbind(x, p); out[] <- sprintf("%.17g", out)
  write.csv(out, paste0("reference/moderated_", name, ".csv"), row.names = FALSE, quote = FALSE)
}
cat("n for d = 0.5:", power.t.test(delta = .5, power = .8)$n, "\n")
# Paired: rows of x are features, columns 1-5 after, 6-10 before, same 5 people.
set.seed(7)
x <- matrix(rnorm(2000), 200) * exp(rnorm(200, 0, .6)) + rnorm(200)
x[1:20, 1:5] <- x[1:20, 1:5] + 2
d <- x[, 1:5] - x[, 6:10]
out <- cbind(x, plain = apply(d, 1, function(v) t.test(v)$p.value),
             moderated = eBayes(lmFit(d, matrix(1, 5)))$p.value[, 1])
out[] <- sprintf("%.17g", out)
write.csv(out, "reference/moderated_paired.csv", row.names = FALSE, quote = FALSE)
# 80% power: SD of a difference is sqrt(2 * (1 - 0.6))
cat("pairs for d = 0.5, r = 0.6:",
    power.t.test(delta = .5, sd = sqrt(.8), power = .8, type = "paired")$n, "\n")

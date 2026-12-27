# What other tools predict for the plan of other_tools.py, and what their tests find in real people.
#   Rscript other_tools.R PATH [R_LIBRARY ...]
# Versions used: pwr 1.3.0, ssize.fdr 1.3, pwrFDR 2.8.9, FDRsamplesize2 0.2.0, ssizeRNA 1.3.3, PROPER 1.30.0,
# RNASeqPower 1.38.0, RnaSeqSampleSize 2.8.0, MultiPower (GitHub, 2026-12-27) and its FDRsampsize 1.0, edgeR, limma.
args <- commandArgs(TRUE)
.libPaths(c(args[-1], .libPaths()))
suppressPackageStartupMessages({library(pwr); library(pwrFDR); library(ssize.fdr); library(FDRsamplesize2); library(edgeR)
                               library(Biobase); library(PROPER)})
pdf(NULL)
set.seed(1)
path <- args[1]
plan <- scan(paste0(path, "_plan.txt"), quiet = TRUE)
fold <- plan[1]; k <- plan[2]; counts <- plan[3] == 1; paired <- plan[3] == 2; sizes <- plan[-(1:3)]
load_part <- function(part) {
  v <- unname(as.matrix(read.table(paste0(path, "_", part, ".txt"))))
  list(depth = v[1, ], y = v[-1, ])     # features x people
}
pilot <- load_part("pilot"); rest <- load_part("rest")
m <- nrow(pilot$y); share <- k / m
out <- NULL
add <- function(tool, test, n, power, false = NA) {
  out <<- rbind(out, data.frame(tool = tool, test = test, split = sub(".*_", "", path), n = n, power = power, false = false))
}
try_tool <- function(tool, test, f) {       # f(n) for every n
  power <- tryCatch(sapply(sizes, f), error = function(e) { cat(tool, "failed:", conditionMessage(e), "\n"); NA * sizes })
  add(tool, test, sizes, power)
}
# The p-value cutoff that gives an FDR of 5% when a share of all tests is real, given power(alpha)
cutoff <- function(power) {
  s <- exp(seq(log(1e-9), log(.05), length = 400))
  ok <- which(sapply(s, function(a) a * (1 - share) / (a * (1 - share) + share * power(a))) <= .05)
  if (length(ok)) s[max(ok)] else 1e-9
}

# Tools for measurements, told the logs as an analyst would test them
logs <- if (paired) pilot$y else if (counts) log(sweep(pilot$y, 2, pilot$depth / mean(pilot$depth), "/") + .5) else log(pilot$y)
sds <- apply(logs, 1, sd); gap <- abs(log(fold))
kind <- if (paired) "paired" else "two.sample"      # paired: the logs are changes
try_tool("pwr, a typical feature, Bonferroni", "t", function(n) pwr.t.test(n, gap / median(sds), .05 / m, type = kind)$power)
try_tool("pwr, a typical feature, alpha for the FDR", "t", function(n) {
  f <- function(a) pwr.t.test(n, gap / median(sds), a, type = kind)$power
  f(cutoff(f))
})
try_tool("FDRsamplesize2", "t", function(n) {
  f <- function(a) average.power.t.test(n, a, delta = rep(gap, m), sigma = sds, type = kind)
  f(cutoff(f))
})
squeezed <- squeezeVar(sds^2, ncol(logs) - 1)       # variances ~ inverse gamma, as its documentation suggests
try_tool("ssize.fdr", "t", local({
  a <- min(squeezed$df.prior, 1e3) / 2
  r <- (if (paired) ssize.oneSampVary else ssize.twoSampVary)(gap, 1e-3, a, a * squeezed$var.prior, fdr = .05, power = .8, pi0 = 1 - share, maxN = max(sizes))
  function(n) r$power[r$power[, 1] == n, 2]
}))
try_tool("pwrFDR", "t", function(n) {
  r <- do.call("pwrFDR", list(effect.size = gap / median(sds), n.sample = n, r.1 = share, alpha = .05,
                                    N.tests = m, type = if (paired) "paired" else "balanced"))
  as.numeric(r$average.power)
})
if (!paired) {      # MultiPower has no paired studies
source(file.path(args[2], "MultiPower.R")); suppressPackageStartupMessages(library(FDRsampsize))
half <- rep(c("a", "b"), length.out = ncol(pilot$y))
try_tool("MultiPower", if (counts) "edgeR" else "t", local({
  par <- if (counts) paramEst(pilot$y, half, 1) else paramEst(logs, half, 2)
  stopifnot(par$m == m)
  function(n) mean(replicate(20, {     # it asks which features change; that is unknown, so any may
    changed <- rep(c(1, 0), c(k, m - k))[sample(m)]
    if (counts) par$logFC <- changed * log2(fold) else par$delta <- changed * gap
    getPower(par, n = n, fdr = .05)
  }))
}))
}

if (counts) {
  d <- calcNormFactors(DGEList(pilot$y))
  d <- estimateTagwiseDisp(estimateCommonDisp(d))
  mu <- rowMeans(pilot$y); disp <- d$tagwise.dispersion
  try_tool("RNASeqPower, a typical gene, alpha for the FDR", "edgeR", function(n) {
    f <- function(a) RNASeqPower::rnapower(depth = median(mu), n = n, cv = sqrt(median(disp)), effect = fold, alpha = a)
    f(cutoff(f))
  })
  try_tool("ssizeRNA", "voom", local({
    r <- ssizeRNA::ssizeRNA_vary(nGenes = m, pi0 = 1 - share, mu = mu, disp = disp, fc = 1 / fold, up = 0,
                                 fdr = .05, power = .8, maxN = max(sizes))
    function(n) r$power[r$power[, 1] == n, 2]
  }))
  try_tool("RnaSeqSampleSize", "edgeR", local({     # only right for rises, so the change is turned around
    y <- pilot$y; dimnames(y) <- list(paste0("g", seq_len(m)), paste0("s", seq_len(ncol(y))))
    known <- RnaSeqSampleSize::est_count_dispersion(y, group = rep(0, ncol(y)))
    function(n) RnaSeqSampleSize::est_power_distribution(n = n, f = .05, m = m, m1 = k, rho = 1 / fold,
                                                         distributionObject = known, repNumber = 15)
  }))
  try_tool("PROPER", "edgeR", local({
    y <- pilot$y; dimnames(y) <- list(seq_len(m), seq_len(ncol(y)))
    par <- PROPER::estParam(Biobase::ExpressionSet(y))      # it cannot take a matrix in R 4.2
    opts <- PROPER::RNAseq.SimOptions.2grp(ngenes = m, lBaselineExpr = par$lmean, lOD = par$lOD, p.DE = share,
                                           lfc = rep(log(fold), k))
    sims <- PROPER::runSims(Nreps = sizes, sim.opts = opts, DEmethod = "edgeR", nsims = 20, verbose = FALSE)
    p <- PROPER::comparePower(sims, alpha.type = "fdr", alpha.nominal = .05, stratify.by = "expr", delta = .5)
    average <- rowMeans(p$power.marginal)
    function(n) average[sizes == n]
  }))

  # The truth for their tests: real people split at random, 5% of features thinned to `fold`
  for (n in sizes) {
    found <- replicate(if (m > 1000) 25 else 100, {
      who <- sample(ncol(rest$y), 2 * n); y <- rest$y[, who]; hit <- sample(m, k)
      y[hit, 1:n] <- rbinom(k * n, y[hit, 1:n], fold)
      g <- rep(1:0, each = n); dge <- calcNormFactors(DGEList(y, lib.size = rest$depth[who], group = g))
      X <- model.matrix(~g)
      e <- estimateTagwiseDisp(estimateCommonDisp(dge))
      p <- cbind(edgeR = exactTest(e)$table$PValue,
                 voom = eBayes(lmFit(voom(dge, X), X))$p.value[, 2],
                 t = eBayes(lmFit(log(sweep(y, 2, rest$depth[who] / mean(rest$depth[who]), "/") + .5), X))$p.value[, 2])
      seen <- apply(p, 2, function(v) p.adjust(v, "BH") <= .05)
      rbind(colMeans(seen[hit, ]), colSums(seen[-hit, ]) / pmax(colSums(seen), 1))
    })
    average <- apply(found, 1:2, mean)
    for (test in 1:3) add(if (test < 3) "TRUTH" else "TRUTH in R", c("edgeR", "voom", "t")[test], n, average[1, test], average[2, test])
  }
}
write.csv(out, paste0(path, ".csv"), row.names = FALSE)

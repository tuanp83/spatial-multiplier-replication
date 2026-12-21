# Bài I, bước 2: CAMS EAC4 (0,75°) trung bình năm 2020 cho các đơn vị (trung bình có trọng số diện tích) + ô lưới chứa tâm.
suppressMessages({ library(terra); library(data.table) })
f <- "../../data/raw/cams_eac4/data_allhours_sfc.nc"
h <- vect("../../data/simulation_inputs/don_vi.gpkg")
V <- c("pm2p5", "aod550", "bcaod550", "omaod550", "suaod550", "duaod550", "tcno2", "tcco", "tcso2", "tchcho")
yr <- 2005 + (0:227) %/% 12
out <- data.table(row = seq_len(nrow(h)) - 1)
for (v in V) { r <- rast(paste0("NETCDF:\"", f, "\":", v)); stopifnot(nlyr(r) == 228)
  m <- mean(r[[yr == 2020]]); out[[v]] <- extract(m, h, fun = mean, exact = TRUE, ID = FALSE)[, 1] }
r <- rast(paste0("NETCDF:\"", f, "\":pm2p5"))[[1]]
out$cell <- cellFromXY(r, crds(centroids(h, inside = TRUE)))
fwrite(out, "../../data/simulation_inputs/cams_eac4_2020.csv"); cat("o luoi khac nhau:", length(unique(out$cell)), " NA:", sum(is.na(out)), "\n")

# Bài I, bước 3: CAMS-GLOB-ANT v6.2 (0,1°) lên các đơn vị; chỉ 2010, 2020; tấn/km²/năm (cách tính như tong_hop_huyen.R của G3).
suppressMessages({ library(terra); library(data.table) })
TIF <- "../../data/raw/cams_glob_ant"
h <- vect("../../data/simulation_inputs/don_vi.gpkg")
NHOM <- list(tong = "sum", nang_luong = "ene", giao_thong = "tro")
fs <- list.files(TIF, "_(2010|2020)\\.tif$", full.names = TRUE)
res <- rbindlist(lapply(fs, function(f) {
  b <- sub("\\.tif$", "", basename(f)); y <- as.integer(sub(".*_", "", b)); v <- sub("_[0-9]{4}$", "", b)
  r <- rast(f); sec <- sub("_[0-9]{2}$", "", names(r)); mo <- as.integer(sub(".*_", "", names(r)))
  ngay <- c(31, ifelse((y %% 4 == 0 & y %% 100 != 0) | y %% 400 == 0, 29, 28), 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
  rbindlist(lapply(names(NHOM), function(k) {
    idx <- which(sec %in% NHOM[[k]]); if (!length(idx)) return(NULL)
    ann <- sum(r[[idx]] * ngay[mo[idx]] * 86400 * 1e3)
    e <- extract(ann, h, fun = mean, exact = TRUE, ID = FALSE)[, 1]
    data.table(row = seq_len(nrow(h)) - 1, bien = v, nam = y, nganh = k, t_km2_nam = e)
  }))
}))
fwrite(res, "../../data/simulation_inputs/phat_thai_2010_2020.csv"); cat("dong:", nrow(res), " file:", length(fs), " NA:", sum(is.na(res$t_km2_nam)), "\n")

# -*- coding: utf-8 -*-
"""Các thiết kế mô phỏng của Bài này: tên -> (địa lý, ψ, κ, ρ, β, θ, n_L, φ_ν, cú sốc)."""
DESIGNS = {
    "base_fixedpi": ("L30", 0.8, 0.7, 0.4, 1.0, 0.5, 90, 0.0, "normal"),
    "nonid_fixedpi": ("L30", 0.8, 0.7, 0.5, 1.0, -0.5, 90, 0.0, "normal"),
    "beta0_fixedpi": ("L30", 0.8, 0.7, 0.4, 0.0, 0.5, 90, 0.0, "normal"),
    "smooth_fixedpi": ("L30", 0.95, 0.7, 0.4, 1.0, 0.5, 90, 0.0, "normal"),
    "small_k5_fixedpi": ("L30", 0.8, 0.5, 0.4, 1.0, 0.5, 90, 0.0, "normal"),
    "small_k7n45_fixedpi": ("L30", 0.8, 0.7, 0.4, 1.0, 0.5, 45, 0.0, "normal"),
    "base_audit": ("L50", 0.8, 0.7, 0.4, 1.0, 0.5, 100, 0.0, "normal"),
    "nonid_audit": ("L50", 0.8, 0.7, 0.5, 1.0, -0.5, 100, 0.0, "normal"),
    "beta0_audit": ("L50", 0.8, 0.7, 0.4, 0.0, 0.5, 100, 0.0, "normal"),
    "rhobnd_audit": ("L50", 0.8, 0.7, 0.9, 1.0, 0.5, 100, 0.0, "normal"),
    "rhoneg_audit": ("L50", 0.8, 0.7, -0.4, 1.0, 0.5, 100, 0.0, "normal"),
    "smooth_audit": ("L50", 0.95, 0.7, 0.4, 1.0, 0.5, 100, 0.0, "normal"),
    "smooth_k9_audit": ("L50", 0.95, 0.9, 0.4, 1.0, 0.5, 200, 0.0, "normal"),
    "small_k5_audit": ("L50", 0.8, 0.5, 0.4, 1.0, 0.5, 60, 0.0, "normal"),
    "hetero_audit": ("L50", 0.8, 0.7, 0.4, 1.0, 0.5, 100, 0.0, "hetero_t"),
    "corrnoise_audit": ("L50", 0.8, 0.7, 0.4, 1.0, 0.5, 100, 0.5, "normal"),
    "nullx_audit": ("L50", 0.8, 0.7, 0.4, 0.0, 0.0, 100, 0.0, "normal"),
    "vn_base": ("VN", 0.8, 0.7, 0.4, 1.0, 0.5, 40, 0.0, "normal"),
    "vn_nonid": ("VN", 0.8, 0.7, 0.5, 1.0, -0.5, 40, 0.0, "normal"),
    "vn_smooth": ("VN", 0.95, 0.9, 0.4, 1.0, 0.5, 60, 0.0, "normal"),
}

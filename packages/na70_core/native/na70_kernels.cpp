// Standard C++17 zero-dependency hot-path native kernels for na70_core.
// Exported via pure `extern "C"` ABI for Python stdlib `ctypes` (no pybind11/cython).
//
// Kernels:
//   1. na70_undistort_se3_f64     : Causal SO(3) SLERP + linear translation SE(3) packet deskew
//   2. na70_voxel_bg_filter_f64   : Range + packed-int64 sorted-voxel binary-search foreground filter
//   3. na70_line_ransac_f64       : Deterministic 3D line RANSAC over bin medians
//
// Strictly deterministic, zero global mutable state, thread-safe, zero heap allocation in hot loops.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#define NA70_API extern "C" __declspec(dllexport)
#else
#define NA70_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

constexpr int64_t kKeyOffset = (1LL << 20);
constexpr int64_t kKeyMask = (1LL << 21) - 1;

inline void mat3_mul(const double* A, const double* B, double* C) noexcept {
    for (int r = 0; r < 3; ++r) {
        const double a0 = A[r * 3 + 0];
        const double a1 = A[r * 3 + 1];
        const double a2 = A[r * 3 + 2];
        C[r * 3 + 0] = a0 * B[0] + a1 * B[3] + a2 * B[6];
        C[r * 3 + 1] = a0 * B[1] + a1 * B[4] + a2 * B[7];
        C[r * 3 + 2] = a0 * B[2] + a1 * B[5] + a2 * B[8];
    }
}

inline void mat3_mul_At_B(const double* A, const double* B, double* C) noexcept {
    for (int r = 0; r < 3; ++r) {
        const double a0 = A[0 * 3 + r];
        const double a1 = A[1 * 3 + r];
        const double a2 = A[2 * 3 + r];
        C[r * 3 + 0] = a0 * B[0] + a1 * B[3] + a2 * B[6];
        C[r * 3 + 1] = a0 * B[1] + a1 * B[4] + a2 * B[7];
        C[r * 3 + 2] = a0 * B[2] + a1 * B[5] + a2 * B[8];
    }
}

inline void so3_log(const double* R, double out_w[3]) noexcept {
    double tr = R[0] + R[4] + R[8];
    double cos_th = 0.5 * (tr - 1.0);
    if (cos_th > 1.0) cos_th = 1.0;
    if (cos_th < -1.0) cos_th = -1.0;
    const double th = std::acos(cos_th);
    const double vx = R[7] - R[5];
    const double vy = R[2] - R[6];
    const double vz = R[3] - R[1];
    if (th < 1e-7) {
        out_w[0] = 0.5 * vx;
        out_w[1] = 0.5 * vy;
        out_w[2] = 0.5 * vz;
        return;
    }
    const double s = std::sin(th);
    if (std::fabs(s) > 1e-6) {
        const double k = 0.5 * th / s;
        out_w[0] = k * vx;
        out_w[1] = k * vy;
        out_w[2] = k * vz;
        return;
    }
    // Near pi: extract unit axis from diagonal of (R + I) / 2
    const double d0 = std::max(0.0, 0.5 * (R[0] + 1.0));
    const double d1 = std::max(0.0, 0.5 * (R[4] + 1.0));
    const double d2 = std::max(0.0, 0.5 * (R[8] + 1.0));
    double ax = std::sqrt(d0), ay = std::sqrt(d1), az = std::sqrt(d2);
    if (ax >= ay && ax >= az && ax > 1e-9) {
        ay = (R[1] + R[3]) / (4.0 * ax);
        az = (R[2] + R[6]) / (4.0 * ax);
    } else if (ay >= az && ay > 1e-9) {
        ax = (R[1] + R[3]) / (4.0 * ay);
        az = (R[5] + R[7]) / (4.0 * ay);
    } else if (az > 1e-9) {
        ax = (R[2] + R[6]) / (4.0 * az);
        ay = (R[5] + R[7]) / (4.0 * az);
    }
    const double n = std::sqrt(ax * ax + ay * ay + az * az);
    if (n > 1e-12) {
        out_w[0] = (ax / n) * th;
        out_w[1] = (ay / n) * th;
        out_w[2] = (az / n) * th;
    } else {
        out_w[0] = out_w[1] = out_w[2] = 0.0;
    }
}

inline void so3_exp(const double w[3], double R[9]) noexcept {
    const double wx = w[0], wy = w[1], wz = w[2];
    const double th2 = wx * wx + wy * wy + wz * wz;
    const double th = std::sqrt(th2);
    double A, B;
    if (th < 1e-6) {
        A = 1.0 - th2 / 6.0 + (th2 * th2) / 120.0;
        B = 0.5 - th2 / 24.0 + (th2 * th2) / 720.0;
    } else {
        A = std::sin(th) / th;
        B = (1.0 - std::cos(th)) / th2;
    }
    const double xx = wx * wx, yy = wy * wy, zz = wz * wz;
    const double xy = wx * wy, xz = wx * wz, yz = wy * wz;
    R[0] = 1.0 - B * (yy + zz);
    R[1] = B * xy - A * wz;
    R[2] = B * xz + A * wy;
    R[3] = B * xy + A * wz;
    R[4] = 1.0 - B * (xx + zz);
    R[5] = B * yz - A * wx;
    R[6] = B * xz - A * wy;
    R[7] = B * yz + A * wx;
    R[8] = 1.0 - B * (xx + yy);
}

inline void slerp_se3_rel(
    double t_q,
    const double* pose_times_s,
    const double* pose_R_ws,
    const double* pose_t_w,
    int n_poses,
    const double* ref_R_ws,
    const double* ref_t_w,
    double max_interp_gap_s,
    double out_R_rel[9],
    double out_t_rel[3],
    int& out_status
) noexcept {
    if (t_q < pose_times_s[0] - 1e-9 || t_q > pose_times_s[n_poses - 1] + 1e-9) {
        out_status = -2;  // out of causal buffer bounds
        return;
    }
    const double* it = std::upper_bound(pose_times_s, pose_times_s + n_poses, t_q);
    int hi = static_cast<int>(it - pose_times_s);
    int lo = hi - 1;
    if (lo < 0) {
        lo = 0;
        hi = 0;
    } else if (hi >= n_poses) {
        lo = n_poses - 1;
        hi = n_poses - 1;
    }

    double R_k[9];
    double t_k[3];
    const bool exact_lo = std::fabs(t_q - pose_times_s[lo]) <= 1e-9;
    const bool exact_hi = !exact_lo && (std::fabs(t_q - pose_times_s[hi]) <= 1e-9);
    if (exact_lo) {
        hi = lo;
    } else if (exact_hi) {
        lo = hi;
    }
    if (lo == hi || std::fabs(pose_times_s[hi] - pose_times_s[lo]) <= 1e-12) {
        const double* R0 = pose_R_ws + lo * 9;
        const double* t0 = pose_t_w + lo * 3;
        for (int i = 0; i < 9; ++i) R_k[i] = R0[i];
        for (int i = 0; i < 3; ++i) t_k[i] = t0[i];
    } else {
        const double dt = pose_times_s[hi] - pose_times_s[lo];
        if (dt <= 0.0 || dt > max_interp_gap_s + 1e-12) {
            out_status = -3;  // interpolation gap exceeded
            return;
        }
        double alpha = (t_q - pose_times_s[lo]) / dt;
        if (alpha < 0.0) alpha = 0.0;
        if (alpha > 1.0) alpha = 1.0;

        const double* R0 = pose_R_ws + lo * 9;
        const double* R1 = pose_R_ws + hi * 9;
        const double* t0 = pose_t_w + lo * 3;
        const double* t1 = pose_t_w + hi * 3;

        double R_delta[9];
        mat3_mul_At_B(R0, R1, R_delta);
        double w[3];
        so3_log(R_delta, w);
        w[0] *= alpha;
        w[1] *= alpha;
        w[2] *= alpha;
        double R_step[9];
        so3_exp(w, R_step);
        mat3_mul(R0, R_step, R_k);
        t_k[0] = t0[0] + alpha * (t1[0] - t0[0]);
        t_k[1] = t0[1] + alpha * (t1[1] - t0[1]);
        t_k[2] = t0[2] + alpha * (t1[2] - t0[2]);
    }

    // R_rel = ref_R^T @ R_k ; t_rel = ref_R^T @ (t_k - ref_t)
    mat3_mul_At_B(ref_R_ws, R_k, out_R_rel);
    const double dx = t_k[0] - ref_t_w[0];
    const double dy = t_k[1] - ref_t_w[1];
    const double dz = t_k[2] - ref_t_w[2];
    out_t_rel[0] = ref_R_ws[0] * dx + ref_R_ws[3] * dy + ref_R_ws[6] * dz;
    out_t_rel[1] = ref_R_ws[1] * dx + ref_R_ws[4] * dy + ref_R_ws[7] * dz;
    out_t_rel[2] = ref_R_ws[2] * dx + ref_R_ws[5] * dy + ref_R_ws[8] * dz;
    out_status = 0;
}

}  // namespace

NA70_API int na70_abi_version() {
    return 1;
}

NA70_API int na70_undistort_se3_f64(
    const double* pts_xyz,
    const double* pt_times_s,
    int n_pts,
    const double* pose_times_s,
    const double* pose_R_ws,
    const double* pose_t_w,
    int n_poses,
    const double* ref_R_ws,
    const double* ref_t_w,
    double max_interp_gap_s,
    double* out_xyz
) {
    if (!pts_xyz || !pt_times_s || !pose_times_s || !pose_R_ws || !pose_t_w ||
        !ref_R_ws || !ref_t_w || !out_xyz || n_pts < 0 || n_poses < 1) {
        return -1;
    }
    if (n_pts == 0) {
        return 0;
    }
    double cached_t = std::numeric_limits<double>::quiet_NaN();
    double R_rel[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t_rel[3] = {0, 0, 0};

    for (int i = 0; i < n_pts; ++i) {
        const double t_q = pt_times_s[i];
        if (!(t_q == cached_t)) {
            int st = 0;
            slerp_se3_rel(
                t_q, pose_times_s, pose_R_ws, pose_t_w, n_poses,
                ref_R_ws, ref_t_w, max_interp_gap_s, R_rel, t_rel, st
            );
            if (st != 0) {
                return st;
            }
            cached_t = t_q;
        }
        const double px = pts_xyz[i * 3 + 0];
        const double py = pts_xyz[i * 3 + 1];
        const double pz = pts_xyz[i * 3 + 2];
        out_xyz[i * 3 + 0] = R_rel[0] * px + R_rel[1] * py + R_rel[2] * pz + t_rel[0];
        out_xyz[i * 3 + 1] = R_rel[3] * px + R_rel[4] * py + R_rel[5] * pz + t_rel[1];
        out_xyz[i * 3 + 2] = R_rel[6] * px + R_rel[7] * py + R_rel[8] * pz + t_rel[2];
    }
    return 0;
}

inline int64_t fast_floor_i64(double v) noexcept {
    const int64_t i = static_cast<int64_t>(v);
    return i - static_cast<int64_t>(v < static_cast<double>(i));
}

inline int64_t clamp_key_axis(int64_t v) noexcept {
    return v < 0 ? 0 : (v > kKeyMask ? kKeyMask : v);
}

inline int branchless_lower_bound(const int64_t* arr, int n, int64_t key) noexcept {
    int lo = 0;
    int len = n;
    while (len > 1) {
        const int half = len >> 1;
        const int mid = lo + half;
        lo = (arr[mid] <= key) ? mid : lo;
        len -= half;
    }
    return (arr[lo] < key) ? (lo + 1) : lo;
}

NA70_API int na70_voxel_bg_filter_f64(
    const double* pts_xyz,
    int n_pts,
    double voxel_size_m,
    double min_range_m,
    double max_range_m,
    const int64_t* sorted_bg_keys,
    const uint8_t* bg_active_mask,
    int n_bg_keys,
    uint8_t* out_fg_mask
) {
    if (!pts_xyz || !out_fg_mask || n_pts < 0 || voxel_size_m <= 0.0 || n_bg_keys < 0) {
        return -1;
    }
    if (n_bg_keys > 0 && !sorted_bg_keys) {
        return -1;
    }
    const double rmin2 = min_range_m * min_range_m;
    const double rmax2 = max_range_m * max_range_m;

    for (int i = 0; i < n_pts; ++i) {
        const double x = pts_xyz[i * 3 + 0];
        const double y = pts_xyz[i * 3 + 1];
        const double z = pts_xyz[i * 3 + 2];
        const double r2 = x * x + y * y + z * z;
        if (!(r2 >= rmin2 && r2 <= rmax2)) {
            out_fg_mask[i] = 0;
            continue;
        }
        if (n_bg_keys == 0) {
            out_fg_mask[i] = 1;
            continue;
        }
        const int64_t ix = clamp_key_axis(fast_floor_i64(x / voxel_size_m) + kKeyOffset);
        const int64_t iy = clamp_key_axis(fast_floor_i64(y / voxel_size_m) + kKeyOffset);
        const int64_t iz = clamp_key_axis(fast_floor_i64(z / voxel_size_m) + kKeyOffset);
        const int64_t key = (ix << 42) | (iy << 21) | iz;

        const int pos = branchless_lower_bound(sorted_bg_keys, n_bg_keys, key);
        const bool hit = (pos < n_bg_keys) && (sorted_bg_keys[pos] == key) &&
                         (!bg_active_mask || bg_active_mask[pos] != 0);
        out_fg_mask[i] = hit ? 0 : 1;
    }
    return 0;
}

NA70_API int na70_line_ransac_f64(
    const double* pts_xyz,
    int n_pts,
    const int32_t* pair_i,
    const int32_t* pair_j,
    int n_pairs,
    double thresh_m,
    double* out_dir_3,
    double* out_pt_3,
    int32_t* out_best_count
) {
    if (!pts_xyz || !pair_i || !pair_j || !out_dir_3 || !out_pt_3 || !out_best_count ||
        n_pts < 2 || n_pairs <= 0 || thresh_m <= 0.0) {
        return -1;
    }
    const double thresh2 = thresh_m * thresh_m;
    int32_t best_cnt = 0;
    double best_sse = std::numeric_limits<double>::infinity();
    double best_u[3] = {1.0, 0.0, 0.0};
    double best_p0[3] = {0.0, 0.0, 0.0};

    for (int k = 0; k < n_pairs; ++k) {
        const int ii = pair_i[k];
        const int jj = pair_j[k];
        if (ii < 0 || ii >= n_pts || jj < 0 || jj >= n_pts || ii == jj) {
            continue;
        }
        const double p0x = pts_xyz[ii * 3 + 0];
        const double p0y = pts_xyz[ii * 3 + 1];
        const double p0z = pts_xyz[ii * 3 + 2];
        const double dx = pts_xyz[jj * 3 + 0] - p0x;
        const double dy = pts_xyz[jj * 3 + 1] - p0y;
        const double dz = pts_xyz[jj * 3 + 2] - p0z;
        const double n2 = dx * dx + dy * dy + dz * dz;
        if (!std::isfinite(n2) || n2 <= 1e-18) {
            continue;
        }
        const double inv_n = 1.0 / std::sqrt(n2);
        const double ux = dx * inv_n;
        const double uy = dy * inv_n;
        const double uz = dz * inv_n;

        int32_t cnt = 0;
        double sse = 0.0;
        for (int m = 0; m < n_pts; ++m) {
            const double rx = pts_xyz[m * 3 + 0] - p0x;
            const double ry = pts_xyz[m * 3 + 1] - p0y;
            const double rz = pts_xyz[m * 3 + 2] - p0z;
            const double al = rx * ux + ry * uy + rz * uz;
            double d2 = (rx * rx + ry * ry + rz * rz) - al * al;
            if (d2 < 0.0) d2 = 0.0;
            if (d2 <= thresh2) {
                ++cnt;
                sse += d2;
            }
        }
        if (cnt > best_cnt || (cnt == best_cnt && cnt >= 2 && sse < best_sse)) {
            best_cnt = cnt;
            best_sse = sse;
            best_u[0] = ux; best_u[1] = uy; best_u[2] = uz;
            best_p0[0] = p0x; best_p0[1] = p0y; best_p0[2] = p0z;
        }
    }

    if (best_cnt < 2) {
        *out_best_count = 0;
        return 1;
    }
    // Canonical sign convention matching _canonical_dir in fitting.py
    if (best_u[0] < 0.0 || (std::fabs(best_u[0]) < 1e-6 && best_u[1] < 0.0)) {
        best_u[0] = -best_u[0];
        best_u[1] = -best_u[1];
        best_u[2] = -best_u[2];
    }
    out_dir_3[0] = best_u[0]; out_dir_3[1] = best_u[1]; out_dir_3[2] = best_u[2];
    out_pt_3[0] = best_p0[0]; out_pt_3[1] = best_p0[1]; out_pt_3[2] = best_p0[2];
    *out_best_count = best_cnt;
    return 0;
}

NA70_API int na70_dilate_sorted_1d_i64(
    const int64_t* sorted_keys,
    int n_keys,
    int64_t step,
    int64_t* out_keys,
    int32_t* out_count
) {
    if (!out_count || n_keys < 0 || step <= 0) {
        return -1;
    }
    if (n_keys == 0) {
        *out_count = 0;
        return 0;
    }
    if (!sorted_keys || !out_keys) {
        return -1;
    }
    // Linear O(N) 3-way merge of (k - step), (k), (k + step) with on-the-fly deduplication.
    int i0 = 0, i1 = 0, i2 = 0;
    int32_t w = 0;
    int64_t last = 0;
    bool has_last = false;
    while (i0 < n_keys || i1 < n_keys || i2 < n_keys) {
        int64_t v = std::numeric_limits<int64_t>::max();
        int src = -1;
        if (i0 < n_keys) {
            const int64_t c0 = sorted_keys[i0] - step;
            v = c0;
            src = 0;
        }
        if (i1 < n_keys) {
            const int64_t c1 = sorted_keys[i1];
            if (src < 0 || c1 < v) {
                v = c1;
                src = 1;
            }
        }
        if (i2 < n_keys) {
            const int64_t c2 = sorted_keys[i2] + step;
            if (src < 0 || c2 < v) {
                v = c2;
                src = 2;
            }
        }
        if (src == 0) ++i0;
        else if (src == 1) ++i1;
        else ++i2;

        if (!has_last || v != last) {
            out_keys[w++] = v;
            last = v;
            has_last = true;
        }
    }
    *out_count = w;
    return 0;
}

NA70_API int na70_merge_unique_sorted_i64(
    const int64_t* a,
    int na,
    const int64_t* b,
    int nb,
    int64_t* out_keys,
    int32_t* out_count
) {
    if (!out_count || na < 0 || nb < 0) {
        return -1;
    }
    if (na == 0 && nb == 0) {
        *out_count = 0;
        return 0;
    }
    if ((na > 0 && !a) || (nb > 0 && !b) || !out_keys) {
        return -1;
    }
    int ia = 0, ib = 0;
    int32_t w = 0;
    int64_t last = 0;
    bool has_last = false;
    while (ia < na || ib < nb) {
        int64_t v;
        if (ib >= nb || (ia < na && a[ia] <= b[ib])) {
            v = a[ia++];
        } else {
            v = b[ib++];
        }
        if (!has_last || v != last) {
            out_keys[w++] = v;
            last = v;
            has_last = true;
        }
    }
    *out_count = w;
    return 0;
}

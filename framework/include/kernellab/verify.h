#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace kernellab {

struct CheckResult {
    bool passed = true;
    double max_abs_err = 0.0;
    double max_rel_err = 0.0;
    std::size_t first_bad_idx = 0;
    double got_val = 0.0;
    double ref_val = 0.0;
    std::size_t bad_count = 0;
    std::size_t nan_or_inf_count = 0;
};

inline void fill_random_uniform(float* data, std::size_t n, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = dist(rng);
    }
}

inline void fill_random_uniform(std::vector<float>& vec, float lo, float hi, uint32_t seed) {
    fill_random_uniform(vec.data(), vec.size(), lo, hi, seed);
}

inline void fill_random_int(
    uint32_t* data, std::size_t n, uint32_t lo, uint32_t hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> dist(lo, hi);
    for (std::size_t i = 0; i < n; ++i) {
        data[i] = dist(rng);
    }
}

inline void fill_sentinel(std::vector<float>& vec, float sentinel = -9999.0f) {
    std::fill(vec.begin(), vec.end(), sentinel);
}

template <typename GotT, typename RefT>
inline CheckResult check_allclose(
    const GotT* got, const RefT* ref, std::size_t n, double atol = 1e-4, double rtol = 1e-4) {
    CheckResult res{};
    for (std::size_t i = 0; i < n; ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++res.nan_or_inf_count;
            if (res.passed) {
                res.passed = false;
                res.first_bad_idx = i;
                res.got_val = g;
                res.ref_val = r;
            }
            ++res.bad_count;
            continue;
        }
        const double abs_err = std::abs(g - r);
        const double rel_err = abs_err / std::max(std::abs(r), 1e-12);
        res.max_abs_err = std::max(res.max_abs_err, abs_err);
        res.max_rel_err = std::max(res.max_rel_err, rel_err);
        if (abs_err > atol + rtol * std::abs(r)) {
            if (res.passed) {
                res.passed = false;
                res.first_bad_idx = i;
                res.got_val = g;
                res.ref_val = r;
            }
            ++res.bad_count;
        }
    }
    return res;
}

template <typename T>
inline CheckResult check_exact(const T* got, const T* ref, std::size_t n) {
    CheckResult res{};
    for (std::size_t i = 0; i < n; ++i) {
        if (got[i] != ref[i]) {
            const double diff = std::abs(static_cast<double>(got[i]) - static_cast<double>(ref[i]));
            res.max_abs_err = std::max(res.max_abs_err, diff);
            if (res.passed) {
                res.passed = false;
                res.first_bad_idx = i;
                res.got_val = static_cast<double>(got[i]);
                res.ref_val = static_cast<double>(ref[i]);
            }
            ++res.bad_count;
        }
    }
    return res;
}

// IEEE-754 binary32 <-> binary16 conversion (host-only, no CUDA header needed).
inline uint16_t fp32_to_fp16(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;

    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        if ((mant & 0x00001000u) != 0u) {
            mant += 0x00002000u;
        }
        return static_cast<uint16_t>(sign | (mant >> 13));
    }
    if (exp >= 31) {
        if ((bits & 0x7fffffffu) > 0x7f800000u) {
            return static_cast<uint16_t>(sign | 0x7e00u); // NaN
        }
        return static_cast<uint16_t>(sign | 0x7c00u); // Inf
    }
    // Round to nearest even.
    const uint32_t round_bit = 0x00001000u;
    if ((mant & round_bit) != 0u && ((mant & 0x00002fffu) != 0u)) {
        mant += round_bit;
        if ((mant & 0x00800000u) != 0u) {
            mant = 0;
            const int32_t next_exp = exp + 1;
            if (next_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7c00u);
            }
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(next_exp) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03ffu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

inline void fill_random_fp16(
    std::vector<uint16_t>& dst, float lo, float hi, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& v : dst) {
        v = fp32_to_fp16(dist(rng));
    }
}

} // namespace kernellab

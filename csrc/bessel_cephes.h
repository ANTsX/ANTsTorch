// Cephes Chebyshev exponentially-scaled modified Bessel functions i0e(x), i1e(x),
// Rician bias correction factor (Manjon et al. 2010), and cardinal cubic B-spline basis.
// Bessel Chebyshev expansions derived from Steven Moshier's Cephes Math Library (3-Clause BSD),
// matching PyTorch ATen/native/Math.h calc_i0e / calc_i1e to < 1e-7 float32 relative error.

#pragma once

#include <cmath>
#include <cstddef>

#if defined(__CUDACC__)
#define ANTSTORCH_HD __host__ __device__ __forceinline__
#else
#define ANTSTORCH_HD inline
#endif

namespace antstorch {

ANTSTORCH_HD double chbevl_f64(double xd, const double* coeff, int len) {
    double b0 = coeff[0];
    double b1 = 0.0;
    double b2 = 0.0;
    for (int i = 1; i < len; ++i) {
        b2 = b1;
        b1 = b0;
        b0 = xd * b1 - b2 + coeff[i];
    }
    return 0.5 * (b0 - b2);
}

ANTSTORCH_HD float cephes_i0e_f32(float raw_x) {
    double xd = std::fabs(static_cast<double>(raw_x));
    if (xd <= 8.0) {
        const double coeff_a[24] = {
            -4.7422713903936630e-13,
            2.9531539251041275e-12,
            -1.7267756668992718e-11,
            9.6757342878580250e-11,
            -5.1897887839065970e-10,
            2.6598236344913910e-9,
            -1.3000250061641811e-8,
            6.0469950065774230e-8,
            -2.6707938530212694e-7,
            1.1173875392248012e-6,
            -4.4167383587608480e-6,
            1.6448448070749410e-5,
            -5.7541950101306730e-5,
            1.8850288509629960e-4,
            -5.7637557453914700e-4,
            1.6394756169415964e-3,
            -4.3243099950506510e-3,
            1.0546460394594956e-2,
            -2.3737414805899360e-2,
            4.9305284239670524e-2,
            -9.4901097048047460e-2,
            1.7162090152220860e-1,
            -3.0468267234319830e-1,
            6.7679527440947600e-1
        };
        return static_cast<float>(chbevl_f64(0.5 * xd - 2.0, coeff_a, 24));
    }
    const double coeff_b[14] = {
        4.2688570932116117e-13,
        7.2790384830767610e-13,
        -1.7979903280515176e-12,
        -1.3217962438868571e-11,
        -3.1498755984468320e-11,
        1.1889473532684340e-11,
        4.9406023716613840e-10,
        3.3962320257683943e-9,
        2.2666689945628956e-8,
        2.0489185889197410e-7,
        2.8913705208093757e-6,
        6.8897583469166140e-5,
        3.3691164782556704e-3,
        8.0449041101410880e-1
    };
    return static_cast<float>(chbevl_f64(32.0 / xd - 2.0, coeff_b, 14) / std::sqrt(xd));
}

ANTSTORCH_HD float cephes_i1e_f32(float raw_x) {
    double xd = std::fabs(static_cast<double>(raw_x));
    double out = 0.0;
    if (xd <= 8.0) {
        const double coeff_a[24] = {
            -4.9444244994608270e-14,
            3.2211155039559475e-13,
            -1.9838667745612306e-12,
            1.1735862281980758e-11,
            -6.6634602928032170e-11,
            3.6255900827860305e-10,
            -1.8872497499951750e-9,
            9.3815373132059370e-9,
            -4.4450591242528590e-8,
            2.0032947538791330e-7,
            -8.5687202662961440e-7,
            3.4702513081718194e-6,
            -1.3273163656286427e-5,
            4.7815651075716150e-5,
            -1.6176081582618590e-4,
            5.1228595616872870e-4,
            -1.5135724506313147e-3,
            4.1564229443129070e-3,
            -1.0564084894626180e-2,
            2.4726449030626447e-2,
            -5.2945981208094920e-2,
            1.0264365868984704e-1,
            -1.7641651835783400e-1,
            2.5258718644363360e-1
        };
        out = chbevl_f64(0.5 * xd - 2.0, coeff_a, 24) * xd;
    } else {
        const double coeff_b[14] = {
            -4.5096664497939237e-13,
            -7.2997163869104040e-13,
            2.0394321152496430e-12,
            1.4127314397681191e-11,
            3.2525763828315590e-11,
            -1.8975218222091630e-11,
            -5.5897427163133430e-10,
            -3.8353803307903230e-9,
            -2.6314688436216268e-8,
            -2.5122362388004960e-7,
            -3.8825648088848730e-6,
            -1.1058893876264575e-4,
            -9.7610974913614080e-3,
            7.7857623501828000e-1
        };
        out = chbevl_f64(32.0 / xd - 2.0, coeff_b, 14) / std::sqrt(xd);
    }
    return static_cast<float>(raw_x < 0.0f ? -out : out);
}

ANTSTORCH_HD float rician_correction_factor_f32(float snr) {
    constexpr float kEighthPi = 0.39269908169872415481f;  // 0.125 * pi
    float z = snr * snr;
    float z_q = 0.25f * z;
    float i0 = cephes_i0e_f32(z_q);
    float i1 = cephes_i1e_f32(z_q);
    float part = (2.0f + z) * i0 + z * i1;
    float val = 2.0f + z - kEighthPi * (part * part);
    if (!(val >= 0.001f && val <= 10.0f)) {
        return 1.0f;
    }
    return val;
}

ANTSTORCH_HD float cubic_bspline_basis_f32(float u) {
    float a = std::fabs(u);
    if (a < 1.0f) {
        return (4.0f - 6.0f * a * a + 3.0f * a * a * a) * (1.0f / 6.0f);
    }
    if (a < 2.0f) {
        float t = 2.0f - a;
        return (t * t * t) * (1.0f / 6.0f);
    }
    return 0.0f;
}

}  // namespace antstorch

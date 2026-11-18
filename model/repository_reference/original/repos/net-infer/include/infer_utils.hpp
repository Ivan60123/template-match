#ifndef INFER_UTILS_HPP
#define INFER_UTILS_HPP
#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <opencv2/core.hpp>

static inline bool is_overlap_scalar(const cv::Point2f a[], const cv::Point2f b[]) {
    // 这是一个健壮性实现，确保在任意输入下都能正确判断是否重叠。即便运行的设备不支持AVX512.
    for (int shape = 0; shape < 2; ++shape) {
        const cv::Point2f* pts = (shape == 0 ? a : b);
        for (int i = 0; i < 4; ++i) {
            float nx = pts[(i + 1) & 3].y - pts[i].y;
            float ny = -(pts[(i + 1) & 3].x - pts[i].x);

            float min_a = a[0].x * nx + a[0].y * ny;
            float max_a = min_a;
            float min_b = b[0].x * nx + b[0].y * ny;
            float max_b = min_b;

            for (int k = 1; k < 4; ++k) {
                float pa = a[k].x * nx + a[k].y * ny;
                float pb = b[k].x * nx + b[k].y * ny;
                min_a = std::min(min_a, pa);
                max_a = std::max(max_a, pa);
                min_b = std::min(min_b, pb);
                max_b = std::max(max_b, pb);
            }

            if (max_a < min_b || max_b < min_a) {
                return false;
            }
        }
    }
    return true;
}

#if defined(__AVX__)
    #include <immintrin.h>
static inline bool is_overlap(const cv::Point2f a[], const cv::Point2f b[]) {
    // SAT 求是否重叠（AVX 加速；无 AVX 时自动回退到标量实现）

    // 把 a/b 的 x,y 坐标打平到两个 __m256 向量：前 4 个是 a，后 4 个是 b
    __m256 ax = _mm256_setr_ps(a[0].x, a[1].x, a[2].x, a[3].x, b[0].x, b[1].x, b[2].x, b[3].x);
    __m256 ay = _mm256_setr_ps(a[0].y, a[1].y, a[2].y, a[3].y, b[0].y, b[1].y, b[2].y, b[3].y);

    for (int shape = 0; shape < 2; ++shape) {
        const cv::Point2f* pts = (shape == 0 ? a : b);
        for (int i = 0; i < 4; ++i) {
            float nx = pts[(i + 1) & 3].y - pts[i].y;
            float ny = -(pts[(i + 1) & 3].x - pts[i].x);
            __m256 nx8 = _mm256_set1_ps(nx);
            __m256 ny8 = _mm256_set1_ps(ny);

                // 并行计算 8 条投影：前 4 个是 a，后 4 个是 b
    #if defined(__FMA__)
            __m256 proj = _mm256_fmadd_ps(ax, nx8, _mm256_mul_ps(ay, ny8));
    #else
            __m256 proj = _mm256_add_ps(_mm256_mul_ps(ax, nx8), _mm256_mul_ps(ay, ny8));
    #endif

            // 计算 min/max
            __m256 sh1 = _mm256_shuffle_ps(proj, proj, _MM_SHUFFLE(2, 3, 0, 1));
            __m256 mn1 = _mm256_min_ps(proj, sh1);
            __m256 sh2 = _mm256_shuffle_ps(mn1, mn1, _MM_SHUFFLE(1, 0, 3, 2));
            __m256 mn2 = _mm256_min_ps(mn1, sh2);
            __m256 sh3 = _mm256_shuffle_ps(proj, proj, _MM_SHUFFLE(2, 3, 0, 1));
            __m256 mx1 = _mm256_max_ps(proj, sh3);
            __m256 sh4 = _mm256_shuffle_ps(mx1, mx1, _MM_SHUFFLE(1, 0, 3, 2));
            __m256 mx2 = _mm256_max_ps(mx1, sh4);

            if (mx2[0] < mn2[4] || mx2[4] < mn2[0]) {
                return false;
            }
        }
    }
    return true;
}
#elif defined(__ARM_FEATURE_SIMD32) || defined(__ARM_NEON)
    #include <arm_neon.h>
static inline bool is_overlap(const cv::Point2f a[], const cv::Point2f b[]) {
    // SAT 求是否重叠

    // 把 a/b 的 x,y 坐标打平到两个 float32x4_t 向量：前 4 个是 a，后 4 个是 b
    float32x4x2_t va = vld2q_f32(reinterpret_cast<const float*>(a));
    float32x4_t ax = va.val[0]; // 所有 .x
    float32x4_t ay = va.val[1]; // 所有 .y
    float32x4x2_t vb = vld2q_f32(reinterpret_cast<const float*>(b));
    float32x4_t bx = vb.val[0]; // 所有 .x
    float32x4_t by = vb.val[1]; // 所有 .y

    for (int shape = 0; shape < 2; ++shape) {
        const cv::Point2f* pts = (shape == 0 ? a : b);
        for (int i = 0; i < 4; ++i) {
            // 法线方向
            float nx = pts[(i + 1) & 3].y - pts[i].y;
            float ny = -(pts[(i + 1) & 3].x - pts[i].x);
            float32x4_t nx8 = vdupq_n_f32(nx);
            float32x4_t ny8 = vdupq_n_f32(ny);

            // 并行计算 8 条投影：前 4 个是 a，后 4 个是 b
            float32x4_t proj_a = vmlaq_f32(vmulq_f32(ax, nx8), ay, ny8);
            float32x4_t proj_b = vmlaq_f32(vmulq_f32(bx, nx8), by, ny8);

            // 计算 min/max
            float32x4_t mn_a = vminq_f32(proj_a, vextq_f32(proj_a, proj_a, 2));
            mn_a = vminq_f32(mn_a, vextq_f32(mn_a, mn_a, 1));
            float32x4_t mx_a = vmaxq_f32(proj_a, vextq_f32(proj_a, proj_a, 2));
            mx_a = vmaxq_f32(mx_a, vextq_f32(mx_a, mx_a, 1));

            float32x4_t mn_b = vminq_f32(proj_b, vextq_f32(proj_b, proj_b, 2));
            mn_b = vminq_f32(mn_b, vextq_f32(mn_b, mn_b, 1));
            float32x4_t mx_b = vmaxq_f32(proj_b, vextq_f32(proj_b, proj_b, 2));
            mx_b = vmaxq_f32(mx_b, vextq_f32(mx_b, mx_b, 1));

            if (vgetq_lane_f32(mx_a, 0) < vgetq_lane_f32(mn_b, 0)
                || vgetq_lane_f32(mx_b, 0) < vgetq_lane_f32(mn_a, 0))
            {
                return false;
            }
        }
    }
    return true;
}
#else
static inline bool is_overlap(const cv::Point2f a[], const cv::Point2f b[]) {
    return is_overlap_scalar(a, b);
}
#endif

static inline int argmax(const float* ptr, int len) {
    int max_arg = static_cast<int>(std::max_element(ptr, ptr + len) - ptr);
    return max_arg;
}

constexpr float inv_sigmoid(float x) {
    return -std::log(1 / x - 1);
}

constexpr float sigmoid(float x) {
    return 1 / (1 + std::exp(-x));
}

#endif // INFER_UTILS_HPP
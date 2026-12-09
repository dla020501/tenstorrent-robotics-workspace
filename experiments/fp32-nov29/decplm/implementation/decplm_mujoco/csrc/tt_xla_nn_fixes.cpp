// 배포된 XLA 커널을 검증용 프로세스 안에서 교체하는 로컬 C++ 수정본.
// 텐서 계산은 ATen의 XLA 연산으로 남으며 CPU로 값을 가져오지 않는다.
#include <ATen/ATen.h>
#include <torch/library.h>

#include <algorithm>
#include <limits>
#include <vector>

namespace decplm {

at::Tensor precise_reduction(const at::Tensor& input,
                             at::OptionalIntArrayRef dimensions, bool keepdim,
                             std::optional<at::ScalarType> dtype, bool mean) {
  // 배포된 TTNN sum은 FP32 누산 옵션을 켜도 입력 정밀도를 잃었다.
  // 값을 CPU에 옮기지 않고 FP32 slice_copy와 덧셈의 이진 트리로 합산한다.
  // log2(N) 단계이며 사용자 코드의 기본 sum/mean과 자동 미분은 유지한다.
  auto result_type = dtype.value_or(
      !mean && at::isIntegralType(input.scalar_type(), true)
          ? at::kLong : input.scalar_type());
  TORCH_CHECK(!mean || at::isFloatingType(result_type),
              "mean requires a floating point dtype in this local XLA fix");
  TORCH_CHECK(!at::isComplexType(result_type),
              "complex reduction is not supported by this local XLA fix");
  auto accumulation_type = (result_type == at::kHalf || result_type == at::kBFloat16)
                               ? at::kFloat : result_type;
  auto result = input.to(accumulation_type);
  std::vector<int64_t> axes;
  if (!dimensions || dimensions->empty()) {
    for (int64_t i = 0; i < input.dim(); ++i) axes.push_back(i);
  } else {
    for (auto d : *dimensions) {
      int64_t rank = std::max(int64_t(1), input.dim());
      TORCH_CHECK(d >= -rank && d < rank, "Dimension out of range");
      auto axis = d < 0 ? d + rank : d;
      TORCH_CHECK(std::find(axes.begin(), axes.end(), axis) == axes.end(),
                  "Reduction dimension appears multiple times");
      axes.push_back(axis);
    }
  }
  if (input.dim() == 0) return result.to(result_type);
  std::sort(axes.rbegin(), axes.rend());
  int64_t count = 1;
  for (auto axis : axes) count *= input.size(axis);
  for (auto axis : axes) {
    int64_t size = result.size(axis);
    if (size == 0) {
      auto shape = result.sizes().vec();
      shape[axis] = 1;
      result = at::zeros(shape, result.options());
    }
    while (size > 1) {
      int64_t paired = size - size % 2;
      auto even = at::slice_copy(result, axis, 0, paired, 2);
      auto odd = at::slice_copy(result, axis, 1, paired, 2);
      auto combined = even + odd;
      // 홀수 길이의 마지막 값도 그대로 다음 단계에 전달한다.
      result = size % 2 ? at::cat({combined, at::slice_copy(result, axis, size - 1, size)}, axis)
                        : combined;
      size = (size + 1) / 2;
    }
    if (!keepdim) result = result.squeeze(axis);
  }
  if (mean) {
    result = count == 0 ? at::full_like(result, std::numeric_limits<double>::quiet_NaN())
                         : result * (1.0 / static_cast<double>(count));
  }
  return result.to(result_type);
}

at::Tensor sum(const at::Tensor& input, std::optional<at::ScalarType> dtype) {
  return precise_reduction(input, std::nullopt, false, dtype, false);
}

at::Tensor sum_dim(const at::Tensor& input, at::OptionalIntArrayRef dimensions,
                    bool keepdim, std::optional<at::ScalarType> dtype) {
  return precise_reduction(input, dimensions, keepdim, dtype, false);
}

at::Tensor mean(const at::Tensor& input, std::optional<at::ScalarType> dtype) {
  return precise_reduction(input, std::nullopt, false, dtype, true);
}

at::Tensor mean_dim(const at::Tensor& input, at::OptionalIntArrayRef dimensions,
                     bool keepdim, std::optional<at::ScalarType> dtype) {
  return precise_reduction(input, dimensions, keepdim, dtype, true);
}

at::Tensor elu_backward(const at::Tensor& grad, const at::Scalar& alpha,
                        const at::Scalar& scale, const at::Scalar& input_scale,
                        bool is_result, const at::Tensor& saved) {
  TORCH_CHECK(!is_result || alpha.toDouble() >= 0,
              "In-place ELU backward with negative alpha is unsupported");
  auto positive = saved > 0;
  at::Tensor negative;
  if (is_result) {
    // 순전파 결과를 저장했을 때만 결과+alpha*scale 식을 사용한다.
    negative = (saved + alpha.toDouble() * scale.toDouble()) * input_scale;
  } else {
    // 기본 ELU/CELU는 원래 입력을 저장하므로 지수함수 미분을 적용한다.
    auto safe_input = at::where(positive, at::zeros_like(saved), saved);
    negative = at::exp(safe_input * input_scale) *
               (alpha.toDouble() * scale.toDouble() * input_scale.toDouble());
  }
  return grad * at::where(positive, at::full_like(saved, scale), negative);
}

at::Tensor selu(const at::Tensor& input) {
  // 순전파 전용 XLA SELU 대신 기본 ELU의 합성 자동 미분 경로를 유지한다.
  // 사용자 정의 autograd::Function이나 CPU backward는 사용하지 않는다.
  return at::elu(input, 1.6732632423543772, 1.0507009873554805, 1.0);
}

at::Tensor celu(const at::Tensor& input, const at::Scalar& alpha) {
  TORCH_CHECK(alpha.toDouble() != 0.0, "CELU alpha must be nonzero");
  // 기존 Celu IR의 alpha 해시 누락을 피하고, 계수를 해시하는 기본 ELU로 보낸다.
  return at::elu(input, alpha, 1.0, 1.0 / alpha.toDouble());
}

std::pair<int64_t, int64_t> pair(at::IntArrayRef values,
                                std::pair<int64_t, int64_t> fallback) {
  if (values.empty()) return fallback;
  TORCH_CHECK(values.size() == 1 || values.size() == 2);
  return {values[0], values.size() == 1 ? values[0] : values[1]};
}

at::Tensor normalize_pool(const at::Tensor& value, int64_t h, int64_t w,
                          int64_t kh, int64_t kw, int64_t sh, int64_t sw,
                          int64_t ph, int64_t pw, bool ceil_mode,
                          bool count_include_pad,
                          std::optional<int64_t> divisor_override) {
  if (divisor_override) return value / static_cast<double>(*divisor_override);
  if (count_include_pad && !ceil_mode)
    return value / static_cast<double>(kh * kw);
  int64_t oh = value.size(-2), ow = value.size(-1);
  std::vector<double> divisors;
  for (int64_t i = 0; i < oh; ++i) {
    int64_t hs = i * sh - ph, he = std::min(hs + kh, h + ph);
    for (int64_t j = 0; j < ow; ++j) {
      int64_t ws = j * sw - pw, we = std::min(ws + kw, w + pw);
      int64_t count = count_include_pad
                          ? (he - hs) * (we - ws)
                          : (std::min(he, h) - std::max(hs, int64_t(0))) *
                                (std::min(we, w) - std::max(ws, int64_t(0)));
      TORCH_CHECK(count > 0);
      divisors.push_back(static_cast<double>(count));
    }
  }
  // 분모는 텐서 값이 아닌 크기·커널·패딩으로만 결정되는 상수다.
  auto counts = at::tensor(divisors, at::TensorOptions().dtype(at::kDouble))
                    .to(value.options()).reshape({1, 1, oh, ow});
  return value / counts;
}

at::Tensor avg_pool2d(const at::Tensor& input, at::IntArrayRef kernel_size,
                     at::IntArrayRef stride, at::IntArrayRef padding,
                     bool ceil_mode, bool count_include_pad,
                     std::optional<int64_t> divisor_override) {
  // 기본 pooling 커널의 수치 차이를 피하도록 기본 연산으로 합산한다.
  // 기존 tt-mlir의 평균 풀링 커널 자체를 재빌드했다는 의미는 아니다.
  TORCH_CHECK(input.dim() == 3 || input.dim() == 4);
  auto [kh, kw] = pair(kernel_size, {0, 0});
  auto [sh, sw] = pair(stride, {kh, kw});
  auto [ph, pw] = pair(padding, {0, 0});
  TORCH_CHECK(kh > 0 && kw > 0 && sh > 0 && sw > 0);
  TORCH_CHECK(ph >= 0 && pw >= 0 && ph <= kh / 2 && pw <= kw / 2);
  TORCH_CHECK(!divisor_override || *divisor_override != 0);
  bool unbatched = input.dim() == 3;
  auto value = unbatched ? input.unsqueeze(0) : input;
  int64_t h = value.size(-2), w = value.size(-1);
  auto floor_divide = [](int64_t numerator, int64_t denominator) {
    return numerator >= 0 ? numerator / denominator
                          : -((-numerator + denominator - 1) / denominator);
  };
  int64_t oh = floor_divide(h + 2 * ph - kh + (ceil_mode ? sh - 1 : 0), sh) + 1;
  int64_t ow = floor_divide(w + 2 * pw - kw + (ceil_mode ? sw - 1 : 0), sw) + 1;
  if (ceil_mode && (oh - 1) * sh >= h + ph) --oh;
  if (ceil_mode && (ow - 1) * sw >= w + pw) --ow;
  TORCH_CHECK(oh > 0 && ow > 0);
  auto padded = at::constant_pad_nd(value, {pw, std::max(pw, (ow - 1) * sw + kw - pw - w),
                                          ph, std::max(ph, (oh - 1) * sh + kh - ph - h)}, 0);
  auto result = at::zeros({value.size(0), value.size(1), oh, ow}, value.options());
  for (int64_t r = 0; r < kh; ++r) {
    for (int64_t c = 0; c < kw; ++c) {
      auto piece = at::slice_copy(at::slice_copy(padded, 2, r, r + oh * sh, sh),
                                  3, c, c + ow * sw, sw);
      result = result + piece;
    }
  }
  result = normalize_pool(result, h, w, kh, kw, sh, sw, ph, pw,
                          ceil_mode, count_include_pad, divisor_override);
  return unbatched ? result.squeeze(0) : result;
}

at::Tensor avg_pool2d_backward(const at::Tensor& grad_output,
                               const at::Tensor& input,
                               at::IntArrayRef kernel_size,
                               at::IntArrayRef stride,
                               at::IntArrayRef padding, bool ceil_mode,
                               bool count_include_pad,
                               std::optional<int64_t> divisor_override) {
  TORCH_CHECK(input.dim() == 3 || input.dim() == 4);
  auto [kh, kw] = pair(kernel_size, {0, 0});
  auto [sh, sw] = pair(stride, {kh, kw});
  auto [ph, pw] = pair(padding, {0, 0});
  TORCH_CHECK(kh > 0 && kw > 0 && sh > 0 && sw > 0);
  TORCH_CHECK(!divisor_override || *divisor_override != 0);
  bool unbatched = input.dim() == 3;
  auto grad = unbatched ? grad_output.unsqueeze(0) : grad_output;
  int64_t h = input.size(-2), w = input.size(-1);
  int64_t oh = grad.size(-2), ow = grad.size(-1);

  // 패딩 포함 여부와 ceil의 마지막 불완전 창을 CPU 정의와 맞춘다.
  grad = normalize_pool(grad, h, w, kh, kw, sh, sw, ph, pw,
                        ceil_mode, count_include_pad, divisor_override);

  // 잘못된 interior-pad 변환을 통과하지 않도록 행 우선 순서로 0을 삽입한다.
  // backend 내부의 view 경로에서 남던 차이를 피하도록 함수형 copy를 쓴다.
  // slice_copy/view_copy는 그래프 연산이며 CPU 텐서 전송이 아니다.
  if (sw > 1) {
    std::vector<at::Tensor> pieces(sw, at::zeros_like(grad));
    pieces[0] = grad;
    grad = at::view_copy(at::stack(pieces, -1), {grad.size(0), grad.size(1), grad.size(2), grad.size(3) * sw});
  }
  if (sh > 1) {
    std::vector<at::Tensor> pieces(sh, at::zeros_like(grad));
    pieces[0] = grad;
    grad = at::view_copy(at::stack(pieces, -2), {grad.size(0), grad.size(1), grad.size(2) * sh, grad.size(3)});
  }
  int64_t sparse_h = (oh - 1) * sh + 1, sparse_w = (ow - 1) * sw + 1;
  grad = at::slice_copy(at::slice_copy(grad, 2, 0, sparse_h), 3, 0, sparse_w);
  auto result = at::zeros({grad.size(0), grad.size(1), h, w}, grad.options());
  for (int64_t r = 0; r < kh; ++r) {
    for (int64_t c = 0; c < kw; ++c) {
      int64_t top = r - ph, left = c - pw;
      int64_t ys = std::max(int64_t(0), -top), ye = std::min(sparse_h, h - top);
      int64_t xs = std::max(int64_t(0), -left), xe = std::min(sparse_w, w - left);
      if (ys >= ye || xs >= xe) continue;
      auto piece = at::slice_copy(at::slice_copy(grad, 2, ys, ye), 3, xs, xe);
      int64_t dest_y = top + ys, dest_x = left + xs;
      auto padded = at::constant_pad_nd(piece, {dest_x, w - dest_x - (xe - xs),
                                                dest_y, h - dest_y - (ye - ys)}, 0);
      result = result + padded;
    }
  }
  return unbatched ? result.squeeze(0) : result;
}

}  // namespace decplm

TORCH_LIBRARY_IMPL(aten, XLA, m) {
  m.impl("sum", TORCH_FN(decplm::sum));
  m.impl("sum.dim_IntList", TORCH_FN(decplm::sum_dim));
  m.impl("mean", TORCH_FN(decplm::mean));
  m.impl("mean.dim", TORCH_FN(decplm::mean_dim));
  m.impl("elu_backward", TORCH_FN(decplm::elu_backward));
  m.impl("celu", TORCH_FN(decplm::celu));
  m.impl("avg_pool2d", TORCH_FN(decplm::avg_pool2d));
  m.impl("avg_pool2d_backward", TORCH_FN(decplm::avg_pool2d_backward));
}

TORCH_LIBRARY_IMPL(aten, AutogradXLA, m) {
  m.impl("selu", TORCH_FN(decplm::selu));
}

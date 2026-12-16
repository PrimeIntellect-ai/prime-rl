#include <ATen/Parallel.h>
#include <ATen/cpu/vec/functional.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

inline uint32_t lowbias32(uint32_t x) {
  x ^= x >> 16;
  x *= 0x7FEB352Du;
  x ^= x >> 15;
  x *= 0x846CA68Bu;
  x ^= x >> 16;
  return x;
}

inline at::BFloat16 float_to_bf16_stochastic(float value, uint32_t seed) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7F800000u) == 0x7F800000u) {
    return at::BFloat16(value);
  }
  bits += lowbias32(seed) & 0xFFFFu;
  return at::BFloat16(static_cast<uint16_t>(bits >> 16), at::BFloat16::from_bits());
}

inline void store_bf16_stochastic(
    at::BFloat16* dst,
    const float* src,
    int64_t count,
    uint32_t base_seed) {
  for (int64_t k = 0; k < count; ++k) {
    dst[k] = float_to_bf16_stochastic(src[k], base_seed + static_cast<uint32_t>(k));
  }
}

struct TensorSpan {
  float* param;
  const void* grad;
  void* compute_param;
  float* exp_avg;
  float* exp_avg_sq;
  bool grad_bfloat16;
  bool compute_param_bfloat16;
  bool stochastic_rounding;
  uint32_t rounding_seed;
  int64_t begin;
  int64_t end;
  float step_size;
  float bias_correction2_sqrt;
};

struct SignSgdTensorSpan {
  float* param;
  const void* grad;
  void* compute_param;
  bool grad_bfloat16;
  bool compute_param_bfloat16;
  bool stochastic_rounding;
  uint32_t rounding_seed;
  int64_t begin;
  int64_t end;
};

struct BFloat16CopySpan {
  float* destination;
  const at::BFloat16* source;
  bool add;
  int64_t begin;
  int64_t end;
};

void check_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu(), name, " must be on CPU");
  TORCH_CHECK(tensor.scalar_type() == torch::kFloat32, name, " must be float32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
}

void check_grad(const torch::Tensor& tensor) {
  TORCH_CHECK(tensor.device().is_cpu(), "grad must be on CPU");
  TORCH_CHECK(
      tensor.scalar_type() == torch::kFloat32 || tensor.scalar_type() == torch::kBFloat16,
      "grad must be float32 or bfloat16");
  TORCH_CHECK(tensor.is_contiguous(), "grad must be contiguous");
}

void copy_or_add_bfloat16_span(const BFloat16CopySpan& span, int64_t begin, int64_t end) {
  float* destination_data = span.destination + begin;
  const at::BFloat16* source_data = span.source + begin;
  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;
  constexpr int64_t block_size = 2 * Vec::size();
  int64_t i = 0;
  const int64_t size = end - begin;
  for (; i <= size - block_size; i += block_size) {
    const BVec source_vec = BVec::loadu(source_data + i);
    auto [source0, source1] = at::vec::convert_to_float<at::BFloat16>(source_vec);
    if (span.add) {
      (Vec::loadu(destination_data + i) + source0).store(destination_data + i);
      (Vec::loadu(destination_data + i + Vec::size()) + source1)
          .store(destination_data + i + Vec::size());
    } else {
      source0.store(destination_data + i);
      source1.store(destination_data + i + Vec::size());
    }
  }
  for (; i < size; ++i) {
    const float source_value = static_cast<float>(source_data[i]);
    destination_data[i] = span.add ? destination_data[i] + source_value : source_value;
  }
}

void copy_or_add_bfloat16_multi_(
    const std::vector<torch::Tensor>& destinations,
    const std::vector<torch::Tensor>& sources,
    const std::vector<bool>& add) {
  const auto count = destinations.size();
  TORCH_CHECK(sources.size() == count, "sources and destinations must have the same length");
  TORCH_CHECK(add.size() == count, "add and destinations must have the same length");

  std::vector<BFloat16CopySpan> spans;
  spans.reserve(count);
  int64_t total_numel = 0;
  for (size_t i = 0; i < count; ++i) {
    check_tensor(destinations[i], "destination");
    TORCH_CHECK(sources[i].device().is_cpu(), "source must be on CPU");
    TORCH_CHECK(sources[i].scalar_type() == torch::kBFloat16, "source must be bfloat16");
    TORCH_CHECK(sources[i].is_contiguous(), "source must be contiguous");
    TORCH_CHECK(destinations[i].numel() == sources[i].numel(), "source shape must match destination shape");
    const int64_t numel = destinations[i].numel();
    spans.push_back(BFloat16CopySpan{
        destinations[i].data_ptr<float>(),
        sources[i].const_data_ptr<at::BFloat16>(),
        add[i],
        total_numel,
        total_numel + numel,
    });
    total_numel += numel;
  }

  constexpr int64_t grain_size = 32 * 1024;
  at::parallel_for(0, total_numel, grain_size, [&](int64_t begin, int64_t end) {
    auto span_it = std::upper_bound(
        spans.begin(),
        spans.end(),
        begin,
        [](int64_t offset, const BFloat16CopySpan& span) { return offset < span.end; });
    while (begin < end) {
      TORCH_INTERNAL_ASSERT(span_it != spans.end());
      const int64_t span_begin = begin - span_it->begin;
      const int64_t span_end = std::min(end, span_it->end) - span_it->begin;
      copy_or_add_bfloat16_span(*span_it, span_begin, span_end);
      begin = std::min(end, span_it->end);
      ++span_it;
    }
  });
}

void add_bfloat16_(torch::Tensor destination, const torch::Tensor& source) {
  copy_or_add_bfloat16_multi_({destination}, {source}, {true});
}

void copy_bfloat16_(torch::Tensor destination, const torch::Tensor& source) {
  copy_or_add_bfloat16_multi_({destination}, {source}, {false});
}

void adamw_span(
    const TensorSpan& span,
    int64_t begin,
    int64_t end,
    float beta1,
    float beta2,
    float weight_decay_factor,
    float eps,
    float gradient_scale) {
  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;

  float* param = span.param + begin;
  const float* float_grad = span.grad_bfloat16 ? nullptr : static_cast<const float*>(span.grad) + begin;
  const at::BFloat16* bfloat16_grad =
      span.grad_bfloat16 ? static_cast<const at::BFloat16*>(span.grad) + begin : nullptr;
  at::BFloat16* bfloat16_compute_param =
      span.compute_param != nullptr && span.compute_param_bfloat16
      ? static_cast<at::BFloat16*>(span.compute_param) + begin
      : nullptr;
  float* float_compute_param =
      span.compute_param != nullptr && !span.compute_param_bfloat16
      ? static_cast<float*>(span.compute_param) + begin
      : nullptr;
  float* exp_avg = span.exp_avg + begin;
  float* exp_avg_sq = span.exp_avg_sq + begin;
  const int64_t size = end - begin;

  const Vec beta1_vec(beta1);
  const Vec beta2_vec(beta2);
  const Vec one_minus_beta1(1.0f - beta1);
  const Vec one_minus_beta2(1.0f - beta2);
  const Vec weight_decay_vec(weight_decay_factor);
  const Vec step_size_vec(span.step_size);
  const Vec bias_correction2_sqrt_vec(span.bias_correction2_sqrt);
  const Vec eps_vec(eps);
  const Vec gradient_scale_vec(gradient_scale);

  auto update = [&](int64_t offset, const Vec& grad_vec, int64_t count) {
    Vec param_vec = Vec::loadu(param + offset, count) * weight_decay_vec;
    Vec exp_avg_vec = Vec::loadu(exp_avg + offset, count);
    Vec exp_avg_sq_vec = Vec::loadu(exp_avg_sq + offset, count);
    const Vec scaled_grad = grad_vec * gradient_scale_vec;

    exp_avg_vec = exp_avg_vec * beta1_vec + scaled_grad * one_minus_beta1;
    exp_avg_sq_vec = exp_avg_sq_vec * beta2_vec + scaled_grad * scaled_grad * one_minus_beta2;
    const Vec denominator = exp_avg_sq_vec.sqrt() / bias_correction2_sqrt_vec + eps_vec;
    param_vec = param_vec - step_size_vec * exp_avg_vec / denominator;

    param_vec.store(param + offset, count);
    exp_avg_vec.store(exp_avg + offset, count);
    exp_avg_sq_vec.store(exp_avg_sq + offset, count);
    return param_vec;
  };

  auto block = [&](int64_t i, int64_t count) {
    const int64_t count0 = std::min<int64_t>(count, Vec::size());
    const int64_t count1 = count - count0;
    Vec grad0;
    Vec grad1;
    if (span.grad_bfloat16) {
      const BVec grad_bvec = BVec::loadu(bfloat16_grad + i, count);
      std::tie(grad0, grad1) = at::vec::convert_to_float<at::BFloat16>(grad_bvec);
    } else {
      grad0 = Vec::loadu(float_grad + i, count0);
      grad1 = Vec::loadu(float_grad + i + Vec::size(), count1);
    }
    const Vec param0 = update(i, grad0, count0);
    const Vec param1 = update(i + Vec::size(), grad1, count1);
    if (bfloat16_compute_param != nullptr) {
      if (span.stochastic_rounding) {
        store_bf16_stochastic(
            bfloat16_compute_param + i,
            param + i,
            count,
            span.rounding_seed + static_cast<uint32_t>(begin + i));
      } else {
        at::vec::convert_from_float<at::BFloat16>(param0, param1).store(bfloat16_compute_param + i, count);
      }
    } else if (float_compute_param != nullptr) {
      param0.store(float_compute_param + i, count0);
      param1.store(float_compute_param + i + Vec::size(), count1);
    }
  };

  // The last block may be partial. It runs the same vector code as full blocks, so results don't depend on where
  // at::parallel_for splits the range, which depends on the thread count.
  constexpr int64_t block_size = 2 * Vec::size();
  int64_t i = 0;
  for (; i + block_size <= size; i += block_size) {
    block(i, block_size);
  }
  if (i < size) {
    block(i, size - i);
  }
}

void adamw_step(
    const std::vector<torch::Tensor>& params,
    const std::vector<torch::Tensor>& grads,
    const std::vector<torch::Tensor>& exp_avgs,
    const std::vector<torch::Tensor>& exp_avg_sqs,
    const std::vector<torch::Tensor>& state_steps,
    const std::vector<torch::Tensor>& compute_params,
    double lr,
    double beta1,
    double beta2,
    double weight_decay,
    double eps,
    double gradient_scale,
    const std::vector<int64_t>& rounding_seeds) {
  const auto count = params.size();
  TORCH_CHECK(grads.size() == count, "grads and params must have the same length");
  TORCH_CHECK(exp_avgs.size() == count, "exp_avgs and params must have the same length");
  TORCH_CHECK(exp_avg_sqs.size() == count, "exp_avg_sqs and params must have the same length");
  TORCH_CHECK(state_steps.size() == count, "state_steps and params must have the same length");
  TORCH_CHECK(
      compute_params.empty() || compute_params.size() == count,
      "compute_params must be empty or have the same length as params");
  TORCH_CHECK(
      rounding_seeds.empty() || rounding_seeds.size() == count,
      "rounding_seeds must be empty or have the same length as params");
  if (count == 0) {
    return;
  }

  std::vector<TensorSpan> spans;
  spans.reserve(count);
  int64_t total_numel = 0;
  for (size_t i = 0; i < count; ++i) {
    check_tensor(params[i], "param");
    check_grad(grads[i]);
    check_tensor(exp_avgs[i], "exp_avg");
    check_tensor(exp_avg_sqs[i], "exp_avg_sq");
    check_tensor(state_steps[i], "state_step");
    TORCH_CHECK(params[i].numel() == grads[i].numel(), "grad shape must match param shape");
    TORCH_CHECK(params[i].numel() == exp_avgs[i].numel(), "exp_avg shape must match param shape");
    TORCH_CHECK(params[i].numel() == exp_avg_sqs[i].numel(), "exp_avg_sq shape must match param shape");
    TORCH_CHECK(state_steps[i].numel() == 1, "state_step must contain one value");
    if (!compute_params.empty()) {
      TORCH_CHECK(compute_params[i].device().is_cpu(), "compute_param must be on CPU");
      TORCH_CHECK(
          compute_params[i].scalar_type() == torch::kBFloat16 ||
              compute_params[i].scalar_type() == torch::kFloat32,
          "compute_param must be bfloat16 or float32");
      TORCH_CHECK(compute_params[i].is_contiguous(), "compute_param must be contiguous");
      TORCH_CHECK(params[i].numel() == compute_params[i].numel(), "compute_param shape must match param shape");
    }

    float* step = state_steps[i].data_ptr<float>();
    *step += 1.0f;
    const double bias_correction1 = 1.0 - std::pow(beta1, *step);
    const double bias_correction2 = 1.0 - std::pow(beta2, *step);
    const int64_t numel = params[i].numel();
    spans.push_back(TensorSpan{
        params[i].data_ptr<float>(),
        grads[i].const_data_ptr(),
        compute_params.empty() ? nullptr : compute_params[i].data_ptr(),
        exp_avgs[i].data_ptr<float>(),
        exp_avg_sqs[i].data_ptr<float>(),
        grads[i].scalar_type() == torch::kBFloat16,
        !compute_params.empty() && compute_params[i].scalar_type() == torch::kBFloat16,
        !rounding_seeds.empty(),
        rounding_seeds.empty() ? 0u : static_cast<uint32_t>(rounding_seeds[i]),
        total_numel,
        total_numel + numel,
        static_cast<float>(lr / bias_correction1),
        static_cast<float>(std::sqrt(bias_correction2)),
    });
    total_numel += numel;
  }

  const float beta1_value = static_cast<float>(beta1);
  const float beta2_value = static_cast<float>(beta2);
  const float weight_decay_factor = static_cast<float>(1.0 - lr * weight_decay);
  const float eps_value = static_cast<float>(eps);
  const float gradient_scale_value = static_cast<float>(gradient_scale);
  constexpr int64_t grain_size = 32 * 1024;

  at::parallel_for(0, total_numel, grain_size, [&](int64_t begin, int64_t end) {
    auto span_it = std::upper_bound(
        spans.begin(),
        spans.end(),
        begin,
        [](int64_t offset, const TensorSpan& span) { return offset < span.end; });
    while (begin < end) {
      TORCH_INTERNAL_ASSERT(span_it != spans.end());
      const int64_t span_begin = begin - span_it->begin;
      const int64_t span_end = std::min(end, span_it->end) - span_it->begin;
      adamw_span(
          *span_it,
          span_begin,
          span_end,
          beta1_value,
          beta2_value,
          weight_decay_factor,
          eps_value,
          gradient_scale_value);
      begin = std::min(end, span_it->end);
      ++span_it;
    }
  });
}

void sign_sgd_span(
    const SignSgdTensorSpan& span,
    int64_t begin,
    int64_t end,
    float minus_lr,
    float minus_lr_weight_decay,
    bool apply_weight_decay) {
  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;

  float* param = span.param + begin;
  const float* float_grad = span.grad_bfloat16 ? nullptr : static_cast<const float*>(span.grad) + begin;
  const at::BFloat16* bfloat16_grad =
      span.grad_bfloat16 ? static_cast<const at::BFloat16*>(span.grad) + begin : nullptr;
  at::BFloat16* bfloat16_compute_param =
      span.compute_param != nullptr && span.compute_param_bfloat16
      ? static_cast<at::BFloat16*>(span.compute_param) + begin
      : nullptr;
  float* float_compute_param =
      span.compute_param != nullptr && !span.compute_param_bfloat16
      ? static_cast<float*>(span.compute_param) + begin
      : nullptr;
  const int64_t size = end - begin;

  const Vec zero_vec(0.0f);
  const Vec one_vec(1.0f);
  const Vec minus_lr_vec(minus_lr);
  const Vec minus_lr_weight_decay_vec(minus_lr_weight_decay);

  auto update = [&](int64_t offset, const Vec& grad_vec) {
    // Comparisons yield all-ones masks; bitwise-and with 1.0f turns them into
    // {0.0f, 1.0f} so the difference is sign(g) with sign(0) == 0.
    const Vec sign_vec = ((zero_vec < grad_vec) & one_vec) - ((grad_vec < zero_vec) & one_vec);
    Vec param_vec = Vec::loadu(param + offset);
    if (apply_weight_decay) {
      param_vec = at::vec::fmadd(param_vec, minus_lr_weight_decay_vec, param_vec);
    }
    param_vec = at::vec::fmadd(sign_vec, minus_lr_vec, param_vec);
    param_vec.store(param + offset);
    return param_vec;
  };

  int64_t i = 0;
  constexpr int64_t block_size = 2 * Vec::size();
  for (; i <= size - block_size; i += block_size) {
    Vec grad0;
    Vec grad1;
    if (span.grad_bfloat16) {
      const BVec grad_bvec = BVec::loadu(bfloat16_grad + i);
      std::tie(grad0, grad1) = at::vec::convert_to_float<at::BFloat16>(grad_bvec);
    } else {
      grad0 = Vec::loadu(float_grad + i);
      grad1 = Vec::loadu(float_grad + i + Vec::size());
    }
    const Vec param0 = update(i, grad0);
    const Vec param1 = update(i + Vec::size(), grad1);
    if (bfloat16_compute_param != nullptr) {
      if (span.stochastic_rounding) {
        store_bf16_stochastic(
            bfloat16_compute_param + i,
            param + i,
            block_size,
            span.rounding_seed + static_cast<uint32_t>(begin + i));
      } else {
        at::vec::convert_from_float<at::BFloat16>(param0, param1).store(bfloat16_compute_param + i);
      }
    } else if (float_compute_param != nullptr) {
      param0.store(float_compute_param + i);
      param1.store(float_compute_param + i + Vec::size());
    }
  }

  for (; i < size; ++i) {
    const float grad_value = span.grad_bfloat16 ? static_cast<float>(bfloat16_grad[i]) : float_grad[i];
    const float sign_value = grad_value > 0.0f ? 1.0f : (grad_value < 0.0f ? -1.0f : 0.0f);
    float param_value = param[i];
    if (apply_weight_decay) {
      param_value = std::fma(param_value, minus_lr_weight_decay, param_value);
    }
    param_value = std::fma(sign_value, minus_lr, param_value);
    param[i] = param_value;
    if (bfloat16_compute_param != nullptr) {
      if (span.stochastic_rounding) {
        bfloat16_compute_param[i] =
            float_to_bf16_stochastic(param_value, span.rounding_seed + static_cast<uint32_t>(begin + i));
      } else {
        bfloat16_compute_param[i] = at::BFloat16(param_value);
      }
    } else if (float_compute_param != nullptr) {
      float_compute_param[i] = param_value;
    }
  }
}

void sign_sgd_step(
    const std::vector<torch::Tensor>& params,
    const std::vector<torch::Tensor>& grads,
    const std::vector<torch::Tensor>& compute_params,
    double lr,
    double weight_decay,
    const std::vector<int64_t>& rounding_seeds) {
  const auto count = params.size();
  TORCH_CHECK(grads.size() == count, "grads and params must have the same length");
  TORCH_CHECK(
      compute_params.empty() || compute_params.size() == count,
      "compute_params must be empty or have the same length as params");
  TORCH_CHECK(
      rounding_seeds.empty() || rounding_seeds.size() == count,
      "rounding_seeds must be empty or have the same length as params");
  if (count == 0) {
    return;
  }

  std::vector<SignSgdTensorSpan> spans;
  spans.reserve(count);
  int64_t total_numel = 0;
  for (size_t i = 0; i < count; ++i) {
    check_tensor(params[i], "param");
    check_grad(grads[i]);
    TORCH_CHECK(params[i].numel() == grads[i].numel(), "grad shape must match param shape");
    if (!compute_params.empty()) {
      TORCH_CHECK(compute_params[i].device().is_cpu(), "compute_param must be on CPU");
      TORCH_CHECK(
          compute_params[i].scalar_type() == torch::kBFloat16 ||
              compute_params[i].scalar_type() == torch::kFloat32,
          "compute_param must be bfloat16 or float32");
      TORCH_CHECK(compute_params[i].is_contiguous(), "compute_param must be contiguous");
      TORCH_CHECK(params[i].numel() == compute_params[i].numel(), "compute_param shape must match param shape");
    }

    const int64_t numel = params[i].numel();
    spans.push_back(SignSgdTensorSpan{
        params[i].data_ptr<float>(),
        grads[i].const_data_ptr(),
        compute_params.empty() ? nullptr : compute_params[i].data_ptr(),
        grads[i].scalar_type() == torch::kBFloat16,
        !compute_params.empty() && compute_params[i].scalar_type() == torch::kBFloat16,
        !rounding_seeds.empty(),
        rounding_seeds.empty() ? 0u : static_cast<uint32_t>(rounding_seeds[i]),
        total_numel,
        total_numel + numel,
    });
    total_numel += numel;
  }

  const float minus_lr = static_cast<float>(-lr);
  const float minus_lr_weight_decay = static_cast<float>(-lr * weight_decay);
  const bool apply_weight_decay = weight_decay > 0.0;
  constexpr int64_t grain_size = 32 * 1024;

  at::parallel_for(0, total_numel, grain_size, [&](int64_t begin, int64_t end) {
    auto span_it = std::upper_bound(
        spans.begin(),
        spans.end(),
        begin,
        [](int64_t offset, const SignSgdTensorSpan& span) { return offset < span.end; });
    while (begin < end) {
      TORCH_INTERNAL_ASSERT(span_it != spans.end());
      const int64_t span_begin = begin - span_it->begin;
      const int64_t span_end = std::min(end, span_it->end) - span_it->begin;
      sign_sgd_span(*span_it, span_begin, span_end, minus_lr, minus_lr_weight_decay, apply_weight_decay);
      begin = std::min(end, span_it->end);
      ++span_it;
    }
  });
}

void set_num_threads(int num_threads) {
  // A thread copies the process-wide default thread count at its first parallel call: once in libtorch (here through
  // at::get_num_threads) and once in this extension, which inlines its own at::internal::lazy_init_num_threads. Torch's
  // DataLoader pin-memory thread lowers that default to 1, so run both initializations before setting the count.
  at::get_num_threads();
  at::internal::lazy_init_num_threads();
  at::set_num_threads(num_threads);
}

struct SquaredNormSpan {
  const void* data;
  bool bfloat16;
  int64_t begin;
  int64_t end;
};

double squared_norm_span(const SquaredNormSpan& span, int64_t begin, int64_t end) {
  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;
  constexpr int64_t block_size = 2 * Vec::size();
  // Sum each run of up to 4K elements in FP32 and the runs in FP64.
  constexpr int64_t run_size = 4 * 1024;
  double sum = 0.0;
  for (int64_t run_begin = begin; run_begin < end; run_begin += run_size) {
    const int64_t run_end = std::min(end, run_begin + run_size);
    Vec sum0(0.0f);
    Vec sum1(0.0f);
    for (int64_t i = run_begin; i < run_end; i += block_size) {
      const int64_t count = std::min(block_size, run_end - i);
      const int64_t count0 = std::min<int64_t>(count, Vec::size());
      Vec value0;
      Vec value1;
      if (span.bfloat16) {
        std::tie(value0, value1) = at::vec::convert_to_float<at::BFloat16>(
            BVec::loadu(static_cast<const at::BFloat16*>(span.data) + i, count));
      } else {
        value0 = Vec::loadu(static_cast<const float*>(span.data) + i, count0);
        value1 = Vec::loadu(static_cast<const float*>(span.data) + i + Vec::size(), count - count0);
      }
      sum0 = sum0 + value0 * value0;
      sum1 = sum1 + value1 * value1;
    }
    sum += at::vec::vec_reduce_all<float>([](Vec& a, Vec& b) { return a + b; }, sum0 + sum1);
  }
  return sum;
}

double squared_norm(const std::vector<torch::Tensor>& tensors) {
  std::vector<SquaredNormSpan> spans;
  spans.reserve(tensors.size());
  int64_t total_numel = 0;
  for (const auto& tensor : tensors) {
    TORCH_CHECK(tensor.device().is_cpu(), "tensor must be on CPU");
    TORCH_CHECK(
        tensor.scalar_type() == torch::kFloat32 || tensor.scalar_type() == torch::kBFloat16,
        "tensor must be float32 or bfloat16");
    TORCH_CHECK(tensor.is_contiguous(), "tensor must be contiguous");
    spans.push_back(SquaredNormSpan{
        tensor.const_data_ptr(),
        tensor.scalar_type() == torch::kBFloat16,
        total_numel,
        total_numel + tensor.numel(),
    });
    total_numel += tensor.numel();
  }
  constexpr int64_t grain_size = 32 * 1024;
  return at::parallel_reduce(
      0,
      total_numel,
      grain_size,
      0.0,
      [&](int64_t begin, int64_t end, double sum) {
        auto span_it = std::upper_bound(
            spans.begin(),
            spans.end(),
            begin,
            [](int64_t offset, const SquaredNormSpan& span) { return offset < span.end; });
        while (begin < end) {
          TORCH_INTERNAL_ASSERT(span_it != spans.end());
          const int64_t span_begin = begin - span_it->begin;
          const int64_t span_end = std::min(end, span_it->end) - span_it->begin;
          sum += squared_norm_span(*span_it, span_begin, span_end);
          begin = std::min(end, span_it->end);
          ++span_it;
        }
        return sum;
      },
      std::plus<double>());
}

struct MuonAccumulateSpan {
  float* momentum;
  at::BFloat16* gradient_sum;
  const void* grad;
  bool grad_bfloat16;
  bool first;
  float mu;
  // With a pointer, the squared norm of the new sum is added to it.
  double* squared_norm;
  // With a pointer (the gradient's own buffer), the Newton-Schulz input of the new momentum and sum is written to it:
  // mu * momentum + gradient_scale * sum with Nesterov, momentum without, as muon_update_input_ computes it.
  at::BFloat16* update;
  bool nesterov;
  int64_t begin;
  int64_t end;
};

double muon_accumulate_span(
    const MuonAccumulateSpan& span,
    int64_t begin,
    int64_t end,
    float gradient_scale,
    bool update_momentum) {
  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;

  float* momentum = span.momentum + begin;
  at::BFloat16* gradient_sum = span.gradient_sum + begin;
  const float* float_grad = span.grad_bfloat16 ? nullptr : static_cast<const float*>(span.grad) + begin;
  const at::BFloat16* bfloat16_grad =
      span.grad_bfloat16 ? static_cast<const at::BFloat16*>(span.grad) + begin : nullptr;
  at::BFloat16* update = span.update == nullptr ? nullptr : span.update + begin;
  const int64_t size = end - begin;
  // The step's first gradient also applies the momentum decay.
  const Vec decay_vec(span.first ? span.mu : 1.0f);
  const Vec gradient_scale_vec(gradient_scale);
  const Vec mu_vec(span.mu);
  // Squares sum in FP32 over runs of up to 4K elements and the runs in FP64, as in squared_norm.
  Vec norm0(0.0f);
  Vec norm1(0.0f);
  double norm = 0.0;

  auto block = [&](int64_t i, int64_t count) {
    const int64_t count0 = std::min<int64_t>(count, Vec::size());
    const int64_t count1 = count - count0;
    Vec grad0;
    Vec grad1;
    if (span.grad_bfloat16) {
      std::tie(grad0, grad1) = at::vec::convert_to_float<at::BFloat16>(BVec::loadu(bfloat16_grad + i, count));
    } else {
      grad0 = Vec::loadu(float_grad + i, count0);
      grad1 = Vec::loadu(float_grad + i + Vec::size(), count1);
    }
    Vec old0(0.0f);
    Vec old1(0.0f);
    if (!span.first) {
      std::tie(old0, old1) = at::vec::convert_to_float<at::BFloat16>(BVec::loadu(gradient_sum + i, count));
    }
    const BVec sum = at::vec::convert_from_float<at::BFloat16>(grad0 + old0, grad1 + old1);
    sum.store(gradient_sum + i, count);
    auto [rounded0, rounded1] = at::vec::convert_to_float<at::BFloat16>(sum);
    // The momentum takes the BF16 sum's increment, so it holds mu * M + scale * sum exactly and a clipped step can
    // correct it with the sum for any clip factor.
    Vec momentum0;
    Vec momentum1;
    if (update_momentum) {
      momentum0 = Vec::loadu(momentum + i, count0) * decay_vec + (rounded0 - old0) * gradient_scale_vec;
      momentum1 = Vec::loadu(momentum + i + Vec::size(), count1) * decay_vec + (rounded1 - old1) * gradient_scale_vec;
      momentum0.store(momentum + i, count0);
      momentum1.store(momentum + i + Vec::size(), count1);
    }
    if (span.squared_norm != nullptr || span.update != nullptr) {
      if (span.squared_norm != nullptr) {
        norm0 = norm0 + rounded0 * rounded0;
        norm1 = norm1 + rounded1 * rounded1;
      }
      if (span.update != nullptr) {
        if (span.nesterov) {
          momentum0 = momentum0 * mu_vec + rounded0 * gradient_scale_vec;
          momentum1 = momentum1 * mu_vec + rounded1 * gradient_scale_vec;
        }
        at::vec::convert_from_float<at::BFloat16>(momentum0, momentum1).store(update + i, count);
      }
    }
  };
  auto flush = [&]() {
    norm += at::vec::vec_reduce_all<float>([](Vec& a, Vec& b) { return a + b; }, norm0 + norm1);
    norm0 = Vec(0.0f);
    norm1 = Vec(0.0f);
  };

  constexpr int64_t block_size = 2 * Vec::size();
  constexpr int64_t run_size = 4 * 1024;
  int64_t i = 0;
  for (; i + block_size <= size; i += block_size) {
    block(i, block_size);
    if (span.squared_norm != nullptr && (i + block_size) % run_size == 0) {
      flush();
    }
  }
  if (i < size) {
    block(i, size - i);
  }
  if (span.squared_norm != nullptr) {
    flush();
  }
  return norm;
}

void muon_accumulate_multi_(
    const std::vector<torch::Tensor>& momentums,
    const std::vector<torch::Tensor>& gradient_sums,
    const std::vector<torch::Tensor>& grads,
    const std::vector<bool>& first,
    const std::vector<double>& mus,
    double gradient_scale,
    bool update_momentum,
    const c10::optional<torch::Tensor>& squared_norms,
    const std::vector<bool>& write_updates,
    const std::vector<bool>& nesterov) {
  const auto count = momentums.size();
  TORCH_CHECK(gradient_sums.size() == count, "gradient_sums and momentums must have the same length");
  TORCH_CHECK(grads.size() == count, "grads and momentums must have the same length");
  TORCH_CHECK(first.size() == count, "first and momentums must have the same length");
  TORCH_CHECK(mus.size() == count, "mus and momentums must have the same length");
  TORCH_CHECK(write_updates.empty() || write_updates.size() == count, "write_updates needs one flag per tensor");
  TORCH_CHECK(nesterov.size() == write_updates.size(), "nesterov needs one flag per tensor");
  TORCH_CHECK(write_updates.empty() || update_momentum, "writing updates needs the momentum update");
  double* norm_data = nullptr;
  if (squared_norms.has_value()) {
    TORCH_CHECK(squared_norms->device().is_cpu(), "squared_norms must be on CPU");
    TORCH_CHECK(squared_norms->scalar_type() == torch::kFloat64, "squared_norms must be float64");
    TORCH_CHECK(squared_norms->is_contiguous(), "squared_norms must be contiguous");
    TORCH_CHECK(squared_norms->numel() == static_cast<int64_t>(count), "squared_norms needs one value per tensor");
    norm_data = squared_norms->data_ptr<double>();
  }

  std::vector<MuonAccumulateSpan> spans;
  spans.reserve(count);
  int64_t total_numel = 0;
  for (size_t i = 0; i < count; ++i) {
    check_tensor(momentums[i], "momentum");
    check_grad(grads[i]);
    TORCH_CHECK(gradient_sums[i].device().is_cpu(), "gradient_sum must be on CPU");
    TORCH_CHECK(gradient_sums[i].scalar_type() == torch::kBFloat16, "gradient_sum must be bfloat16");
    TORCH_CHECK(gradient_sums[i].is_contiguous(), "gradient_sum must be contiguous");
    TORCH_CHECK(momentums[i].numel() == grads[i].numel(), "grad shape must match momentum shape");
    TORCH_CHECK(
        write_updates.empty() || !write_updates[i] || grads[i].scalar_type() == torch::kBFloat16,
        "updates are written over BF16 gradients");
    TORCH_CHECK(momentums[i].numel() == gradient_sums[i].numel(), "gradient_sum shape must match momentum shape");
    const int64_t numel = momentums[i].numel();
    spans.push_back(MuonAccumulateSpan{
        momentums[i].data_ptr<float>(),
        gradient_sums[i].data_ptr<at::BFloat16>(),
        grads[i].const_data_ptr(),
        grads[i].scalar_type() == torch::kBFloat16,
        first[i],
        static_cast<float>(mus[i]),
        norm_data == nullptr ? nullptr : norm_data + i,
        write_updates.empty() || !write_updates[i] ? nullptr : grads[i].data_ptr<at::BFloat16>(),
        !nesterov.empty() && nesterov[i],
        total_numel,
        total_numel + numel,
    });
    total_numel += numel;
  }

  const float gradient_scale_value = static_cast<float>(gradient_scale);
  std::mutex norm_mutex;
  constexpr int64_t grain_size = 32 * 1024;
  at::parallel_for(0, total_numel, grain_size, [&](int64_t begin, int64_t end) {
    auto span_it = std::upper_bound(
        spans.begin(),
        spans.end(),
        begin,
        [](int64_t offset, const MuonAccumulateSpan& span) { return offset < span.end; });
    while (begin < end) {
      TORCH_INTERNAL_ASSERT(span_it != spans.end());
      const int64_t span_begin = begin - span_it->begin;
      const int64_t span_end = std::min(end, span_it->end) - span_it->begin;
      const double norm = muon_accumulate_span(*span_it, span_begin, span_end, gradient_scale_value, update_momentum);
      if (span_it->squared_norm != nullptr) {
        std::lock_guard<std::mutex> lock(norm_mutex);
        *span_it->squared_norm += norm;
      }
      begin = std::min(end, span_it->end);
      ++span_it;
    }
  });
}

void muon_update_input_(
    torch::Tensor& momentum,
    const torch::Tensor& gradient_sum,
    torch::Tensor& update,
    double mu,
    double momentum_decay,
    double momentum_correction,
    double gradient_scale,
    bool nesterov) {
  check_tensor(momentum, "momentum");
  TORCH_CHECK(gradient_sum.device().is_cpu(), "gradient_sum must be on CPU");
  TORCH_CHECK(gradient_sum.scalar_type() == torch::kBFloat16, "gradient_sum must be bfloat16");
  TORCH_CHECK(gradient_sum.is_contiguous(), "gradient_sum must be contiguous");
  TORCH_CHECK(update.device().is_cpu(), "update must be on CPU");
  TORCH_CHECK(update.scalar_type() == torch::kBFloat16, "update must be bfloat16");
  TORCH_CHECK(update.is_contiguous(), "update must be contiguous");
  TORCH_CHECK(
      momentum.numel() == gradient_sum.numel() && momentum.numel() == update.numel(), "shapes must match");

  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;
  float* momentum_data = momentum.data_ptr<float>();
  const at::BFloat16* gradient_sum_data = gradient_sum.const_data_ptr<at::BFloat16>();
  at::BFloat16* update_data = update.data_ptr<at::BFloat16>();
  const bool correct = momentum_decay != 1.0 || momentum_correction != 0.0;
  const Vec mu_vec(static_cast<float>(mu));
  const Vec decay_vec(static_cast<float>(momentum_decay));
  const Vec correction_vec(static_cast<float>(momentum_correction));
  const Vec gradient_scale_vec(static_cast<float>(gradient_scale));

  auto block = [&](int64_t i, int64_t count) {
    const int64_t count0 = std::min<int64_t>(count, Vec::size());
    const int64_t count1 = count - count0;
    auto [sum0, sum1] = at::vec::convert_to_float<at::BFloat16>(BVec::loadu(gradient_sum_data + i, count));
    Vec momentum0 = Vec::loadu(momentum_data + i, count0);
    Vec momentum1 = Vec::loadu(momentum_data + i + Vec::size(), count1);
    if (correct) {
      momentum0 = momentum0 * decay_vec + sum0 * correction_vec;
      momentum1 = momentum1 * decay_vec + sum1 * correction_vec;
      momentum0.store(momentum_data + i, count0);
      momentum1.store(momentum_data + i + Vec::size(), count1);
    }
    if (nesterov) {
      momentum0 = momentum0 * mu_vec + sum0 * gradient_scale_vec;
      momentum1 = momentum1 * mu_vec + sum1 * gradient_scale_vec;
    }
    at::vec::convert_from_float<at::BFloat16>(momentum0, momentum1).store(update_data + i, count);
  };

  constexpr int64_t block_size = 2 * Vec::size();
  const int64_t numel = momentum.numel();
  at::parallel_for(0, (numel + block_size - 1) / block_size, 1024, [&](int64_t begin, int64_t end) {
    for (int64_t block_index = begin; block_index < end; ++block_index) {
      const int64_t i = block_index * block_size;
      block(i, std::min(block_size, numel - i));
    }
  });
}

void muon_apply_(
    torch::Tensor& param,
    const torch::Tensor& delta,
    const c10::optional<torch::Tensor>& compute,
    double decay,
    double scale,
    const c10::optional<int64_t>& rounding_seed) {
  check_tensor(param, "param");
  TORCH_CHECK(delta.device().is_cpu(), "delta must be on CPU");
  TORCH_CHECK(delta.scalar_type() == torch::kBFloat16, "delta must be bfloat16");
  TORCH_CHECK(delta.is_contiguous(), "delta must be contiguous");
  TORCH_CHECK(param.numel() == delta.numel(), "delta shape must match param shape");
  at::BFloat16* compute_data = nullptr;
  if (compute.has_value()) {
    TORCH_CHECK(compute->device().is_cpu(), "compute must be on CPU");
    TORCH_CHECK(compute->scalar_type() == torch::kBFloat16, "compute must be bfloat16");
    TORCH_CHECK(compute->is_contiguous(), "compute must be contiguous");
    TORCH_CHECK(compute->numel() == param.numel(), "compute shape must match param shape");
    compute_data = compute->data_ptr<at::BFloat16>();
  }

  using Vec = at::vec::Vectorized<float>;
  using BVec = at::vec::Vectorized<at::BFloat16>;
  float* param_data = param.data_ptr<float>();
  // compute may alias delta: each block of delta is read before the block of compute is written.
  const at::BFloat16* delta_data = delta.const_data_ptr<at::BFloat16>();
  const Vec decay_vec(static_cast<float>(decay));
  const Vec scale_vec(static_cast<float>(scale));
  const bool stochastic_rounding = rounding_seed.has_value();
  const uint32_t seed_base = stochastic_rounding ? static_cast<uint32_t>(*rounding_seed) : 0u;

  auto block = [&](int64_t i, int64_t count) {
    const int64_t count0 = std::min<int64_t>(count, Vec::size());
    const int64_t count1 = count - count0;
    auto [delta0, delta1] = at::vec::convert_to_float<at::BFloat16>(BVec::loadu(delta_data + i, count));
    const Vec param0 = Vec::loadu(param_data + i, count0) * decay_vec + delta0 * scale_vec;
    const Vec param1 = Vec::loadu(param_data + i + Vec::size(), count1) * decay_vec + delta1 * scale_vec;
    param0.store(param_data + i, count0);
    param1.store(param_data + i + Vec::size(), count1);
    if (compute_data != nullptr) {
      if (stochastic_rounding) {
        store_bf16_stochastic(compute_data + i, param_data + i, count, seed_base + static_cast<uint32_t>(i));
      } else {
        at::vec::convert_from_float<at::BFloat16>(param0, param1).store(compute_data + i, count);
      }
    }
  };

  constexpr int64_t block_size = 2 * Vec::size();
  const int64_t numel = param.numel();
  at::parallel_for(0, (numel + block_size - 1) / block_size, 1024, [&](int64_t begin, int64_t end) {
    for (int64_t block_index = begin; block_index < end; ++block_index) {
      const int64_t i = block_index * block_size;
      block(i, std::min(block_size, numel - i));
    }
  });
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "set_num_threads",
      &set_num_threads,
      "Set the calling thread's intra-op thread count, for these kernels and libtorch's operators");
  module.def(
      "add_bfloat16_",
      &add_bfloat16_,
      "Add a BF16 tensor into an FP32 tensor",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "copy_bfloat16_",
      &copy_bfloat16_,
      "Copy a BF16 tensor into an FP32 tensor",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "copy_or_add_bfloat16_multi_",
      &copy_or_add_bfloat16_multi_,
      "Copy or add BF16 tensors into FP32 tensors",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "adamw_step",
      &adamw_step,
      "Read-only-gradient multi-tensor CPU AdamW",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "sign_sgd_step",
      &sign_sgd_step,
      "Read-only-gradient multi-tensor CPU SignSGD",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "squared_norm",
      &squared_norm,
      "Sum of the squares of FP32 and BF16 tensors",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "muon_accumulate_multi_",
      &muon_accumulate_multi_,
      "Accumulate gradients into Muon momenta and their BF16 sums",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "muon_update_input_",
      &muon_update_input_,
      "Write the BF16 Newton-Schulz input of a Muon update",
      pybind11::call_guard<pybind11::gil_scoped_release>());
  module.def(
      "muon_apply_",
      &muon_apply_,
      "Apply decoupled weight decay and a scaled BF16 Muon update to FP32 parameters, optionally writing their BF16 copy",
      pybind11::call_guard<pybind11::gil_scoped_release>());
}

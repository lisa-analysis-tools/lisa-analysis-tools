#ifndef __LAT_DFFR_DUAL_HH__
#define __LAT_DFFR_DUAL_HH__

// lat_dffr_dual.hh -- the number types of the DFFR segment build: double and cmplx, and forward-mode dual numbers
// that carry Tangents first derivatives with every value. The build (dffr_build_rows of lat_dffr_kernels.hh) is
// written once against the operations below; on dual numbers every table comes with its derivatives with respect to
// the seeded parameters, by the chain rule, which the analytic Fisher matrix contracts.
// * Operations: + - * / between dual numbers and with double or cmplx, the complex product dffr_mul,
// * dffr_polar_unit, dffr_cos, dffr_sin, dffr_sqrt, dffr_fabs, dffr_conj, real() and imag(), a complex from two
// * reals, comparisons on the value, and dffr_value for branches and integer results. DFFRComplexOf<Real>::type is
// * the complex type that goes with Real.
// * A branch acts on the value only: where a floor or a zero guard acts, the tangent is that of the branch taken.
// ! The double and cmplx forms are the expressions the build used before the dual numbers, so that its double
// ! tables stay bit for bit; the dual forms compute their values by the same expressions.

#include "gbt_global.h"   // cmplx, gcmplx, CUDA_CALLABLE_MEMBER
#include "lat_fresnel.hh"  // lat_fresnel_mul, lat_fresnel_polar_unit

#include <cmath>

// ===========================================================================
// double and cmplx
// ===========================================================================

// * The bodies of these two live in lat_fresnel.hh.
// Unit phasor exp(i theta), with one sincos on the device.
CUDA_CALLABLE_MEMBER
inline cmplx dffr_polar_unit(double theta) { return lat_fresnel_polar_unit(theta); }

CUDA_CALLABLE_MEMBER
inline cmplx dffr_mul(const cmplx &left, const cmplx &right) { return lat_fresnel_mul(left, right); }

CUDA_CALLABLE_MEMBER inline double dffr_cos(double angle) { return std::cos(angle); }
CUDA_CALLABLE_MEMBER inline double dffr_sin(double angle) { return std::sin(angle); }
CUDA_CALLABLE_MEMBER inline double dffr_sqrt(double value) { return std::sqrt(value); }
CUDA_CALLABLE_MEMBER inline double dffr_fabs(double value) { return std::fabs(value); }
CUDA_CALLABLE_MEMBER inline cmplx dffr_conj(const cmplx &value) { return gcmplx::conj(value); }
CUDA_CALLABLE_MEMBER inline double dffr_value(double value) { return value; }
CUDA_CALLABLE_MEMBER inline cmplx dffr_value(const cmplx &value) { return value; }

template <class Real>
struct DFFRComplexOf;

template <>
struct DFFRComplexOf<double> {
  using type = cmplx;
};

// ===========================================================================
// Real dual numbers
// ===========================================================================

template <int Tangents>
struct DFFRDual {
  static_assert(Tangents >= 1, "a dual number carries at least one tangent");
  double value;
  double tangent[Tangents];

  DFFRDual() = default;
  // A constant: every tangent zero.
  CUDA_CALLABLE_MEMBER DFFRDual(double constant) : value(constant) {
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1) tangent[direction] = 0.0;
  }
};

// The variable `value` with tangent one in `direction`; a direction outside [0, Tangents) gives a constant.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> dffr_dual_variable(double value, int direction) {
  DFFRDual<Tangents> result(value);
  if (direction >= 0 && direction < Tangents) result.tangent[direction] = 1.0;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline double dffr_value(const DFFRDual<Tangents> &number) {
  return number.value;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator-(const DFFRDual<Tangents> &number) {
  DFFRDual<Tangents> result;
  result.value = -number.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = -number.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator+(const DFFRDual<Tangents> &left,
                                                        const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result;
  result.value = left.value + right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.tangent[direction] + right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator+(const DFFRDual<Tangents> &left, double right) {
  DFFRDual<Tangents> result = left;
  result.value = left.value + right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator+(double left, const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result = right;
  result.value = left + right.value;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator-(const DFFRDual<Tangents> &left,
                                                        const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result;
  result.value = left.value - right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.tangent[direction] - right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator-(const DFFRDual<Tangents> &left, double right) {
  DFFRDual<Tangents> result = left;
  result.value = left.value - right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator-(double left, const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result = -right;
  result.value = left - right.value;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator*(const DFFRDual<Tangents> &left,
                                                        const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result;
  result.value = left.value * right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.value * right.tangent[direction] + left.tangent[direction] * right.value;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator*(const DFFRDual<Tangents> &left, double right) {
  DFFRDual<Tangents> result;
  result.value = left.value * right;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = left.tangent[direction] * right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator*(double left, const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result;
  result.value = left * right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = left * right.tangent[direction];
  return result;
}

// * The value divides as the double path does; the tangents use the quotient, (u' - q v') / v.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator/(const DFFRDual<Tangents> &left,
                                                        const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result;
  result.value = left.value / right.value;
  const double inverse = 1.0 / right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = (left.tangent[direction] - result.value * right.tangent[direction]) * inverse;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator/(const DFFRDual<Tangents> &left, double right) {
  DFFRDual<Tangents> result;
  result.value = left.value / right;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = left.tangent[direction] / right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> operator/(double left, const DFFRDual<Tangents> &right) {
  DFFRDual<Tangents> result;
  result.value = left / right.value;
  const double scale = -result.value / right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = scale * right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator+=(DFFRDual<Tangents> &left, const DFFRDual<Tangents> &right) {
  left = left + right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator+=(DFFRDual<Tangents> &left, double right) {
  left.value = left.value + right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator-=(DFFRDual<Tangents> &left, const DFFRDual<Tangents> &right) {
  left = left - right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator-=(DFFRDual<Tangents> &left, double right) {
  left.value = left.value - right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator*=(DFFRDual<Tangents> &left, const DFFRDual<Tangents> &right) {
  left = left * right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator*=(DFFRDual<Tangents> &left, double right) {
  left = left * right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator/=(DFFRDual<Tangents> &left, const DFFRDual<Tangents> &right) {
  left = left / right;
  return left;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> &operator/=(DFFRDual<Tangents> &left, double right) {
  left = left / right;
  return left;
}

// * Comparisons act on the value, for the branches of the build.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator<(const DFFRDual<Tangents> &left, double right) { return left.value < right; }
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator>(const DFFRDual<Tangents> &left, double right) { return left.value > right; }
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator<=(const DFFRDual<Tangents> &left, double right) { return left.value <= right; }
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator>=(const DFFRDual<Tangents> &left, double right) { return left.value >= right; }
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator<(double left, const DFFRDual<Tangents> &right) { return left < right.value; }
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator>(double left, const DFFRDual<Tangents> &right) { return left > right.value; }
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator<(const DFFRDual<Tangents> &left, const DFFRDual<Tangents> &right) {
  return left.value < right.value;
}
template <int Tangents>
CUDA_CALLABLE_MEMBER inline bool operator>(const DFFRDual<Tangents> &left, const DFFRDual<Tangents> &right) {
  return left.value > right.value;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> dffr_cos(const DFFRDual<Tangents> &angle) {
  DFFRDual<Tangents> result;
  result.value = std::cos(angle.value);
  const double slope = -std::sin(angle.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = slope * angle.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> dffr_sin(const DFFRDual<Tangents> &angle) {
  DFFRDual<Tangents> result;
  result.value = std::sin(angle.value);
  const double slope = std::cos(angle.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = slope * angle.tangent[direction];
  return result;
}

// ! At zero the slope is infinite; the tangents are set to zero there instead of NaN.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> dffr_sqrt(const DFFRDual<Tangents> &number) {
  DFFRDual<Tangents> result;
  result.value = std::sqrt(number.value);
  const double slope = (result.value > 0.0) ? 0.5 / result.value : 0.0;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = slope * number.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDual<Tangents> dffr_fabs(const DFFRDual<Tangents> &number) {
  return (number.value < 0.0) ? -number : number;
}

// ===========================================================================
// Complex dual numbers
// ===========================================================================

template <int Tangents>
struct DFFRDualComplex {
  static_assert(Tangents >= 1, "a dual number carries at least one tangent");
  cmplx value;
  cmplx tangent[Tangents];

  DFFRDualComplex() = default;
  // Constants: every tangent zero.
  CUDA_CALLABLE_MEMBER DFFRDualComplex(double real_part, double imag_part) : value(real_part, imag_part) {
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1) tangent[direction] = cmplx(0.0, 0.0);
  }
  CUDA_CALLABLE_MEMBER DFFRDualComplex(const cmplx &constant) : value(constant) {
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1) tangent[direction] = cmplx(0.0, 0.0);
  }
  CUDA_CALLABLE_MEMBER DFFRDualComplex(const DFFRDual<Tangents> &real_part, const DFFRDual<Tangents> &imag_part)
      : value(real_part.value, imag_part.value) {
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1)
      tangent[direction] = cmplx(real_part.tangent[direction], imag_part.tangent[direction]);
  }

  CUDA_CALLABLE_MEMBER DFFRDual<Tangents> real() const {
    DFFRDual<Tangents> part;
    part.value = value.real();
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1) part.tangent[direction] = tangent[direction].real();
    return part;
  }
  CUDA_CALLABLE_MEMBER DFFRDual<Tangents> imag() const {
    DFFRDual<Tangents> part;
    part.value = value.imag();
#pragma unroll
    for (int direction = 0; direction < Tangents; direction += 1) part.tangent[direction] = tangent[direction].imag();
    return part;
  }
};

template <int Tangents>
struct DFFRComplexOf<DFFRDual<Tangents>> {
  using type = DFFRDualComplex<Tangents>;
};

template <int Tangents>
CUDA_CALLABLE_MEMBER inline cmplx dffr_value(const DFFRDualComplex<Tangents> &number) {
  return number.value;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator-(const DFFRDualComplex<Tangents> &number) {
  DFFRDualComplex<Tangents> result;
  result.value = -number.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = -number.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator+(const DFFRDualComplex<Tangents> &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value + right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.tangent[direction] + right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator+(const DFFRDualComplex<Tangents> &left,
                                                               const cmplx &right) {
  DFFRDualComplex<Tangents> result = left;
  result.value = left.value + right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator+(const cmplx &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result = right;
  result.value = left + right.value;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator-(const DFFRDualComplex<Tangents> &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value - right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.tangent[direction] - right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator-(const DFFRDualComplex<Tangents> &left,
                                                               const cmplx &right) {
  DFFRDualComplex<Tangents> result = left;
  result.value = left.value - right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator-(const cmplx &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result = -right;
  result.value = left - right.value;
  return result;
}

// * Complex products by dffr_mul, as the double path forms them.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> dffr_mul(const DFFRDualComplex<Tangents> &left,
                                                              const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = dffr_mul(left.value, right.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] =
        dffr_mul(left.value, right.tangent[direction]) + dffr_mul(left.tangent[direction], right.value);
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> dffr_mul(const DFFRDualComplex<Tangents> &left,
                                                              const cmplx &right) {
  DFFRDualComplex<Tangents> result;
  result.value = dffr_mul(left.value, right);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = dffr_mul(left.tangent[direction], right);
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> dffr_mul(const cmplx &left,
                                                              const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = dffr_mul(left, right.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = dffr_mul(left, right.tangent[direction]);
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator*(const DFFRDualComplex<Tangents> &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  return dffr_mul(left, right);
}

// * Real times complex by the scalar product of gcmplx, as the double path forms it.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator*(double left, const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left * right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = left * right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator*(const DFFRDualComplex<Tangents> &left, double right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value * right;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = left.tangent[direction] * right;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator*(const DFFRDual<Tangents> &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value * right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.value * right.tangent[direction] + left.tangent[direction] * right.value;
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator*(const DFFRDualComplex<Tangents> &left,
                                                               const DFFRDual<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value * right.value;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = left.tangent[direction] * right.value + left.value * right.tangent[direction];
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator*(const DFFRDual<Tangents> &left, const cmplx &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value * right;
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1) result.tangent[direction] = left.tangent[direction] * right;
  return result;
}

// * The value divides by the division of gcmplx, as the double path does; the tangents use the quotient,
// * (u' - q v') / v, with one reciprocal of v.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> operator/(const DFFRDualComplex<Tangents> &left,
                                                               const DFFRDualComplex<Tangents> &right) {
  DFFRDualComplex<Tangents> result;
  result.value = left.value / right.value;
  const double norm = right.value.real() * right.value.real() + right.value.imag() * right.value.imag();
  const cmplx inverse = (1.0 / norm) * gcmplx::conj(right.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] =
        dffr_mul(left.tangent[direction] - dffr_mul(result.value, right.tangent[direction]), inverse);
  return result;
}

template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> dffr_conj(const DFFRDualComplex<Tangents> &number) {
  DFFRDualComplex<Tangents> result;
  result.value = gcmplx::conj(number.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = gcmplx::conj(number.tangent[direction]);
  return result;
}

// * d exp(i theta) = i exp(i theta) d theta, so d ln P stays exact however large the phase.
template <int Tangents>
CUDA_CALLABLE_MEMBER inline DFFRDualComplex<Tangents> dffr_polar_unit(const DFFRDual<Tangents> &theta) {
  DFFRDualComplex<Tangents> result;
  result.value = dffr_polar_unit(theta.value);
#pragma unroll
  for (int direction = 0; direction < Tangents; direction += 1)
    result.tangent[direction] = cmplx(-result.value.imag() * theta.tangent[direction],
                                      result.value.real() * theta.tangent[direction]);
  return result;
}

#endif  // __LAT_DFFR_DUAL_HH__

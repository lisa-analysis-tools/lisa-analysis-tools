#ifndef __DETECTOR_HPP__
#define __DETECTOR_HPP__

// gbt_global.h transitively brings in cuda_complex.hpp + the CUDA_DEVICE /
// CUDA_KERNEL / cmplx typedef set. Do not add a separate "cuda_complex.hpp"
// include -- there is one sprint-wide copy, owned by GPUBackendTools.
#include "gbt_global.h"
#include <iostream>

#if defined(__CUDACC__) || defined(__CUDA_COMPILATION__)
#define Orbits OrbitsGPU
#else
#define Orbits OrbitsCPU
#endif

#include "lisaconstants_values.h"
#define Clight LISACONSTANTS_SPEED_OF_LIGHT

class Vec {
 public:
  double x;
  double y;
  double z;

  CUDA_DEVICE
  Vec() {
    x = 0.0;
    y = 0.0;
    z = 0.0;
  }

  CUDA_DEVICE
  Vec(double x_, double y_, double z_) {
    x = x_;
    y = y_;
    z = z_;
  }

  CUDA_DEVICE
  Vec add(Vec a, Vec b) {
    Vec c(0., 0., 0.);
    c.x = a.x + b.x;
    c.y = a.y + b.y;
    c.z = a.z + b.z;
    return c;
  }

  CUDA_DEVICE
  Vec minus(Vec a, Vec b) {
    Vec c(0., 0., 0.);
    c.x = a.x + b.x;
    c.y = a.y + b.y;
    c.z = a.z + b.z;
    return c;
  }

  CUDA_DEVICE
  Vec operator-(const Vec& other) const {
    Vec out(0., 0., 0.);
    out.x = this->x - other.x;
    out.y = this->y - other.y;
    out.z = this->z - other.z;
    return out;
  }

  CUDA_DEVICE
  Vec operator+(const Vec& other) const {
    Vec out(0., 0., 0.);
    out.x = this->x + other.x;
    out.y = this->y + other.y;
    out.z = this->z + other.z;
    return out;
  }

  CUDA_DEVICE
  // Non-const version: Allows modification of elements
  double& operator[](int index) {
    if (index < 0 || index >= 3) {
      printf("BAD INDEX");
    }
    if (index == 0)
      return this->x;
    if (index == 1)
      return this->y;
    return this->z;  // (index == 2)
  }

  CUDA_DEVICE
  // Non-const version: Allows modification of elements
  Vec operator/(double val) {
    return *this * (1.0 / val);
  }

  CUDA_DEVICE
  // Non-const version: Allows modification of elements
  Vec operator*(double val) {
    Vec out(0., 0., 0.);
    out.x = this->x * val;
    out.y = this->y * val;
    out.z = this->z * val;
    return out;
  }

  CUDA_DEVICE
  double dot(Vec other) {
    double _dot = 0.0;
    _dot += this->x * other.x;
    _dot += this->y * other.y;
    _dot += this->z * other.z;
    return _dot;
  }
};

class Orbits {
 public:
  double sc_t0;
  double sc_dt;
  int sc_N;
  double ltt_t0;
  double ltt_dt;
  int ltt_N;
  double* n_arr;
  double* ltt_arr;
  double* x_arr;
  int nlinks;
  int nspacecraft;
  double armlength;
  int* links;
  int* sc_r;
  int* sc_e;

  Orbits(double sc_t0_, double sc_dt_, int sc_N_, double ltt_t0_,
         double ltt_dt_, int ltt_N_, double* n_arr_, double* ltt_arr_,
         double* x_arr_, int* links_, int* sc_r_, int* sc_e_,
         double armlength_) {
    sc_t0 = sc_t0_;
    sc_dt = sc_dt_;
    sc_N = sc_N_;

    ltt_t0 = ltt_t0_;
    ltt_dt = ltt_dt_;
    ltt_N = ltt_N_;

    n_arr = n_arr_;
    ltt_arr = ltt_arr_;
    x_arr = x_arr_;
    nlinks = 6;
    nspacecraft = 3;

    sc_r = sc_r_;
    sc_e = sc_e_;
    links = links_;
    armlength = armlength_;
  };

  CUDA_DEVICE
  int get_sc_r_from_arr(int i) { return sc_r[i]; };

  CUDA_DEVICE
  int get_sc_e_from_arr(int i) { return sc_e[i]; };
  CUDA_DEVICE int get_link_from_arr(int i) { return links[i]; };

  // The row of a table before the time t. -1: t is outside of the table.
  CUDA_DEVICE int get_window(double t, double t0, double dt, int N);
  // Whether both tables, positions and light travel times, hold the time t
  CUDA_DEVICE bool has(double t);
  // t itself if both tables hold it or end less than reach before it or after it. Otherwise the nearest such time.
  CUDA_DEVICE double nearest_time(double t, double reach = 0.0);
  CUDA_DEVICE Vec get_normal_unit_vec(double t, int link);
  CUDA_DEVICE bool get_place(double t, double t0, double dt, int N, int* window,
                             double* part);
  CUDA_DEVICE double interpolate(double part, double* in_arr, int window,
                                 int major_ndim, int major_ind, int ndim,
                                 int pos);
  // These two say whether t is on the grid. If not, the first or the last interval goes on in a straight line.
  CUDA_DEVICE bool find_light_travel_time(double* ltt, double t, int link);
  CUDA_DEVICE bool find_pos(Vec* x, double t, int sc);
  CUDA_DEVICE int get_link_ind(int link);
  CUDA_DEVICE int get_sc_ind(int sc);
  CUDA_DEVICE double get_light_travel_time(double t, int link);
  CUDA_DEVICE Vec get_pos(double t, int sc);
  // A sample needs the light from up to about 70 s before it. If that is before the first row, the first interval
  // goes on in a straight line, while get_light_travel_time and get_pos give 0 outside of the tables.
  CUDA_DEVICE double get_light_travel_time_extended(double t, int link);
  CUDA_DEVICE Vec get_pos_extended(double t, int sc);
  CUDA_DEVICE void get_normal_unit_vec_ptr(Vec* vec, double t, int link);
  CUDA_DEVICE void get_pos_ptr(Vec* vec, double t, int sc);
  void get_light_travel_time_arr(double* ltt, double* t, int* link, int num);
  void get_pos_arr(double* pos_x, double* pos_y, double* pos_z, double* t,
                   int* sc, int num);
  void get_normal_unit_vec_arr(double* normal_unit_vec_x,
                               double* normal_unit_vec_y,
                               double* normal_unit_vec_z, double* t, int* link,
                               int num);
  void dealloc(){};
};

// Objects such as Orbits are passed to a kernel by value: `KERNEL_OBJECT Orbits orbits_in`. They then lie in the
// constant memory of the GPU, and no call needs cudaMalloc, cudaMemcpy and cudaFree. __grid_constant__ keeps one
// copy for all threads. Without it every thread copies the object to its stack, because its methods need an address.
// A class with virtual methods cannot be passed: build that object in the kernel.
#ifdef __CUDACC__
#define KERNEL_OBJECT const __grid_constant__
#else
#define KERNEL_OBJECT const
#endif

// The address of such an object. The methods are not marked const, but must not change it.
template <class T>
CUDA_CALLABLE_MEMBER T* in_place(const T& object) {
  return const_cast<T*>(&object);
}

#endif  // __DETECTOR_HPP__

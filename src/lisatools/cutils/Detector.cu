#include "Detector.hpp"
#include "gbt_global.h"
#include "stdio.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

// ============================================================================
// Macro Definitions for CPU/GPU Compatibility
// ============================================================================
#if defined(__CUDACC__) || defined(__CUDA_COMPILATION__)
#define Orbits OrbitsGPU
#else
#define Orbits OrbitsCPU
#endif

// Thread block sizes
#define NUM_THREADS 64

CUDA_DEVICE
int Orbits::get_window(double t, double t0, double dt, int N) {
  int window;
  double part;
  return get_place(t, t0, dt, N, &window, &part) ? window : -1;
}

CUDA_DEVICE
bool Orbits::has(double t) {
  return (get_window(t, sc_t0, sc_dt, sc_N) != -1) &&
         (get_window(t, ltt_t0, ltt_dt, ltt_N) != -1);
}

CUDA_DEVICE
double Orbits::nearest_time(double t, double reach) {
  double sc_last = sc_t0 + (sc_N - 1) * sc_dt;
  double ltt_last = ltt_t0 + (ltt_N - 1) * ltt_dt;
  double first = ((sc_t0 > ltt_t0) ? sc_t0 : ltt_t0) - reach;
  double last = ((sc_last < ltt_last) ? sc_last : ltt_last) + reach;
  return (t < first) ? first : ((t > last) ? last : t);
}

CUDA_DEVICE
int Orbits::get_link_ind(int link) {
  if (link == 12)
    return 0;
  else if (link == 23)
    return 1;
  else if (link == 31)
    return 2;
  else if (link == 13)
    return 3;
  else if (link == 32)
    return 4;
  else if (link == 21)
    return 5;
  else {
#ifdef __CUDACC__
    // printf("BAD link ind. Must be 12, 23, 31, 13, 32, 21.");
#else
    std::ostringstream oss;
    oss << "BAD link ind. Must be 12, 23, 31, 13, 32, 21. Link ind entered is ("
        << link << ")." << std::endl;
    std::string var = oss.str();
    throw std::invalid_argument(var);
#endif  // __CUDACC__
  }
  return -1;
}

CUDA_DEVICE
int Orbits::get_sc_ind(int sc) {
  if (sc == 1)
    return 0;
  else if (sc == 2)
    return 1;
  else if (sc == 3)
    return 2;
  else {
#ifdef __CUDACC__
    // printf("BAD sc ind. Must be 1,2,3. %d\n", sc);
#else
    std::ostringstream oss;
    oss << "Bad sc ind. Must be 1,2,3. Input sc is " << sc << " " << std::endl;
    std::string var = oss.str();
    throw std::invalid_argument(var);
#endif  // __CUDACC__
  }
  return 0;
}

// Linear interpolation: the window of t on the uniform grid of a table and the place in it, from 0 to
// 1, come from one division. They are the same for all columns. False if t is not on the grid: then it
// is the first or the last window, with a place below 0 or above 1.
// The rows are t0, t0 + dt, ..., t0 + (N - 1) * dt. The last one ends the last interval. A thousandth
// of a step more is allowed at both ends, for times that were rounded.
CUDA_DEVICE
bool Orbits::get_place(double t, double t0, double dt, int N, int* window,
                       double* part) {
  double x = (t - t0) / dt;
  int row = int(x);
  *window = (row < 0) ? 0 : ((row > N - 2) ? N - 2 : row);
  *part = x - *window;
  return (x > -1e-3) && (x < N - 1 + 1e-3);
}

CUDA_DEVICE
double Orbits::interpolate(double part, double* in_arr, int window,
                           int major_ndim, int major_ind, int ndim, int pos) {
  double up = in_arr[((window + 1) * major_ndim + major_ind) * ndim + pos];
  double down = in_arr[(window * major_ndim + major_ind) * ndim + pos];
  return (up - down) * part + down;
}

CUDA_DEVICE
void Orbits::get_normal_unit_vec_ptr(Vec* vec, double t, int link) {
  Vec _tmp = get_normal_unit_vec(t, link);
  vec->x = _tmp.x;
  vec->y = _tmp.y;
  vec->z = _tmp.z;
}

CUDA_DEVICE
Vec Orbits::get_normal_unit_vec(double t, int link) {
  int window;
  double part;
  if (!get_place(t, sc_t0, sc_dt, sc_N, &window, &part)) {
    // out of bounds
    return Vec(0.0, 0.0, 0.0);
  }

  int link_ind = get_link_ind(link);
  return Vec(interpolate(part, n_arr, window, nlinks, link_ind, 3, 0),
             interpolate(part, n_arr, window, nlinks, link_ind, 3, 1),
             interpolate(part, n_arr, window, nlinks, link_ind, 3, 2));
}

CUDA_DEVICE
bool Orbits::find_light_travel_time(double* ltt, double t, int link) {
  int window;
  double part;
  bool on_grid = get_place(t, ltt_t0, ltt_dt, ltt_N, &window, &part);
  *ltt = interpolate(part, ltt_arr, window, nlinks, get_link_ind(link), 1, 0);
  return on_grid;
}

CUDA_DEVICE
double Orbits::get_light_travel_time(double t, int link) {
  double ltt;
  return find_light_travel_time(&ltt, t, link) ? ltt : 0.0;
}

CUDA_DEVICE
double Orbits::get_light_travel_time_extended(double t, int link) {
  double ltt;
  find_light_travel_time(&ltt, t, link);
  return ltt;
}

CUDA_DEVICE
bool Orbits::find_pos(Vec* x, double t, int sc) {
  int window;
  double part;
  bool on_grid = get_place(t, sc_t0, sc_dt, sc_N, &window, &part);
  int sc_ind = get_sc_ind(sc);
  x->x = interpolate(part, x_arr, window, nspacecraft, sc_ind, 3, 0);
  x->y = interpolate(part, x_arr, window, nspacecraft, sc_ind, 3, 1);
  x->z = interpolate(part, x_arr, window, nspacecraft, sc_ind, 3, 2);
  return on_grid;
}

CUDA_DEVICE
Vec Orbits::get_pos(double t, int sc) {
  Vec x(0.0, 0.0, 0.0);
  return find_pos(&x, t, sc) ? x : Vec(0.0, 0.0, 0.0);
}

CUDA_DEVICE
Vec Orbits::get_pos_extended(double t, int sc) {
  Vec x(0.0, 0.0, 0.0);
  find_pos(&x, t, sc);
  return x;
}

CUDA_DEVICE
void Orbits::get_pos_ptr(Vec* vec, double t, int sc) {
  Vec _tmp = get_pos(t, sc);
  vec->x = _tmp.x;
  vec->y = _tmp.y;
  vec->z = _tmp.z;
}

CUDA_KERNEL
void get_light_travel_time_kernel(double* ltt, double* t, int* link, int num,
                                  Orbits& orbits) {
  int start, end, increment;
#ifdef __CUDACC__
  start = blockIdx.x * blockDim.x + threadIdx.x;
  end = num;
  increment = gridDim.x * blockDim.x;
#else   // __CUDACC__
  start = 0;
  end = num;
  increment = 1;
#endif  // __CUDACC__

  for (int i = start; i < end; i += increment) {
    ltt[i] = orbits.get_light_travel_time(t[i], link[i]);
  }
}

void Orbits::get_light_travel_time_arr(double* ltt, double* t, int* link,
                                       int num) {
#ifdef __CUDACC__
  int num_blocks = std::ceil((num + NUM_THREADS - 1) / NUM_THREADS);

  // copy self to GPU
  Orbits* orbits_gpu;
  gpuErrchk(cudaMalloc(&orbits_gpu, sizeof(Orbits)));
  gpuErrchk(
      cudaMemcpy(orbits_gpu, this, sizeof(Orbits), cudaMemcpyHostToDevice));

  get_light_travel_time_kernel<<<num_blocks, NUM_THREADS>>>(ltt, t, link, num,
                                                            *orbits_gpu);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

  gpuErrchk(cudaFree(orbits_gpu));

#else  // __CUDACC__

  get_light_travel_time_kernel(ltt, t, link, num, *this);

#endif  // __CUDACC__
}

CUDA_KERNEL
void get_pos_kernel(double* pos_x, double* pos_y, double* pos_z, double* t,
                    int* sc, int num, Orbits& orbits) {
  int start, end, increment;
#ifdef __CUDACC__
  start = blockIdx.x * blockDim.x + threadIdx.x;
  end = num;
  increment = gridDim.x * blockDim.x;
#else   // __CUDACC__
  start = 0;
  end = num;
  increment = 1;
#endif  // __CUDACC__
  Vec _tmp(0.0, 0.0, 0.0);

  for (int i = start; i < end; i += increment) {
    _tmp = orbits.get_pos(t[i], sc[i]);
    pos_x[i] = _tmp.x;
    pos_y[i] = _tmp.y;
    pos_z[i] = _tmp.z;
  }
}

void Orbits::get_pos_arr(double* pos_x, double* pos_y, double* pos_z, double* t,
                         int* sc, int num) {
#ifdef __CUDACC__
  int num_blocks = std::ceil((num + NUM_THREADS - 1) / NUM_THREADS);

  // copy self to GPU
  Orbits* orbits_gpu;
  gpuErrchk(cudaMalloc(&orbits_gpu, sizeof(Orbits)));
  gpuErrchk(
      cudaMemcpy(orbits_gpu, this, sizeof(Orbits), cudaMemcpyHostToDevice));

  get_pos_kernel<<<num_blocks, NUM_THREADS>>>(pos_x, pos_y, pos_z, t, sc, num,
                                              *orbits_gpu);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

  gpuErrchk(cudaFree(orbits_gpu));

#else  // __CUDACC__

  get_pos_kernel(pos_x, pos_y, pos_z, t, sc, num, *this);

#endif  // __CUDACC__
}

CUDA_KERNEL
void get_normal_unit_vec_kernel(double* normal_unit_vec_x,
                                double* normal_unit_vec_y,
                                double* normal_unit_vec_z, double* t, int* link,
                                int num, Orbits& orbits) {
  int start, end, increment;
#ifdef __CUDACC__
  start = blockIdx.x * blockDim.x + threadIdx.x;
  end = num;
  increment = gridDim.x * blockDim.x;
#else   // __CUDACC__
  start = 0;
  end = num;
  increment = 1;
#endif  // __CUDACC__
  Vec _tmp(0.0, 0.0, 0.0);

  for (int i = start; i < end; i += increment) {
    _tmp = orbits.get_normal_unit_vec(t[i], link[i]);
    normal_unit_vec_x[i] = _tmp.x;
    normal_unit_vec_y[i] = _tmp.y;
    normal_unit_vec_z[i] = _tmp.z;
  }
}

void Orbits::get_normal_unit_vec_arr(double* normal_unit_vec_x,
                                     double* normal_unit_vec_y,
                                     double* normal_unit_vec_z, double* t,
                                     int* link, int num) {
#ifdef __CUDACC__
  int num_blocks = std::ceil((num + NUM_THREADS - 1) / NUM_THREADS);

  // copy self to GPU
  Orbits* orbits_gpu;
  gpuErrchk(cudaMalloc(&orbits_gpu, sizeof(Orbits)));
  gpuErrchk(
      cudaMemcpy(orbits_gpu, this, sizeof(Orbits), cudaMemcpyHostToDevice));

  get_normal_unit_vec_kernel<<<num_blocks, NUM_THREADS>>>(
      normal_unit_vec_x, normal_unit_vec_y, normal_unit_vec_z, t, link, num,
      *orbits_gpu);
  cudaDeviceSynchronize();
  gpuErrchk(cudaGetLastError());

  gpuErrchk(cudaFree(orbits_gpu));

#else  // __CUDACC__

  get_normal_unit_vec_kernel(normal_unit_vec_x, normal_unit_vec_y,
                             normal_unit_vec_z, t, link, num, *this);

#endif  // __CUDACC__
}
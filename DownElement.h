// SPDX-FileCopyrightText: 2017 Technical University of Munich
//
// SPDX-License-Identifier: BSD-3-Clause
/**
 * @file
 *  This file is part of PUML
 *
 *  For conditions of distribution and use, please see the copyright
 *  notice in the file 'COPYING' at the root directory of this package
 *  and the copyright notice at https://github.com/TUM-I5/PUMGen
 *
 * @author Sebastian Rettenberger <sebastian.rettenberger@tum.de>
 */

#ifndef PUML_DOWNELEMENT_H
#define PUML_DOWNELEMENT_H

#include <algorithm>
#include <cstring>
#include <functional>

#include "Types.h"

namespace PUML::internal {

/**
 * Sorts an array of a fixed, very small size (N < 10 in all cases).
 *
 * Every two entries are compared and put in order, without a branch: the order
 * they come in is as good as random, so that a processor could not foresee it.
 */
template <typename T, std::size_t N>
constexpr void exchangeSort(T* data) {
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = i + 1; j < N; ++j) {
      const T lower = std::min(data[i], data[j]);
      const T upper = std::max(data[i], data[j]);
      data[i] = lower;
      data[j] = upper;
    }
  }
}

/**
 * A hashable element defined by the global ids of
 * the down elements
 *
 * @tparam N The number of down elements
 */
template <unsigned int N>
using DownElement = std::array<GlobalId, N>;

template <unsigned int N>
struct DownElementHash {
  auto operator()(const DownElement<N>& element) const -> std::size_t {
    std::size_t h = std::hash<GlobalId>{}(element[0]);
    for (unsigned int i = 1; i < N; i++) {
      hashCombine(h, element[i]);
    }

    return h;
  }

  /**
   * Taken from: https://stackoverflow.com/questions/2590677/how-do-i-combine-hash-values-in-c0x
   */
  template <typename T>
  static void hashCombine(std::size_t& seed, const T& v) {
    const std::hash<T> hasher{};
    seed ^= hasher(v) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
  }
};

} // namespace PUML::internal

#endif // PUML_DOWNELEMENT_H

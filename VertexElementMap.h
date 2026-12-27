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

#ifndef PUML_VERTEXELEMENTMAP_H
#define PUML_VERTEXELEMENTMAP_H

#include "DownElement.h"
#include "LocalIdMap.h"
#include "Types.h"
#include <array>

namespace PUML::internal {

/**
 * Maps a list of local vertex ids, in any order, to the local id of the element
 * they define.
 */
template <unsigned int N>
class VertexElementMap {
  public:
  using Key = typename LocalIdMap<std::array<LocalId, N>>::Prepared;

  /** The key of the element with these vertices; see LocalIdMap::prepare. */
  [[nodiscard]] auto prepare(const std::array<LocalId, N>& vertices) const -> Key {
    return m_ids.prepare(normalize(vertices));
  }

  auto add(const Key& key) -> LocalId { return m_ids.add(key); }

  auto add(const std::array<LocalId, N>& vertices) -> LocalId {
    return m_ids.add(normalize(vertices));
  }

  [[nodiscard]] auto find(const std::array<LocalId, N>& vertices) const -> LocalId {
    return m_ids.find(normalize(vertices));
  }

  [[nodiscard]] auto size() const -> Size { return m_ids.size(); }

  void clear() { m_ids.clear(); }

  /** Announces how many elements are going to be added. */
  void reserve(Size elements) { m_ids.reserve(elements); }

  private:
  static auto normalize(const std::array<LocalId, N>& vertices) -> std::array<LocalId, N> {
    auto key = vertices;
    exchangeSort<LocalId, N>(key.data());
    return key;
  }

  LocalIdMap<std::array<LocalId, N>> m_ids;
};

} // namespace PUML::internal

#endif // PUML_VERTEXELEMENTMAP_H

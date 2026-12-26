// SPDX-FileCopyrightText: 2026 Technical University of Munich
//
// SPDX-License-Identifier: BSD-3-Clause

/**
 * @file
 *  This file is part of PUML
 *
 *  For conditions of distribution and use, please see the copyright
 *  notice in the file 'COPYING' at the root directory of this package
 *  and the copyright notice at https://github.com/TUM-I5/PUML
 */

#ifndef PUML_LOCALIDMAP_H
#define PUML_LOCALIDMAP_H

#include "Types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

namespace PUML::internal {

/**
 * Gives local ids to keys, counting up in the order in which the keys arrive.
 * A key is an id, or a list of ids.
 *
 * The entries sit in one open-addressed table rather than in nodes of their
 * own, so growing the map costs a handful of allocations instead of one per
 * key, and a probe stays in cache.
 *
 * The table of a large mesh does not fit into the caches, and nearly every
 * search in it waits for the memory. Whoever has many keys to look up prepares
 * a few of them before searching the first one, so that these waits overlap.
 */
template <typename T>
class LocalIdMap {
  public:
  /** A key with its hash, by which it is searched. */
  struct Prepared {
    T key;
    Size hash;
  };

  /**
   * Prepares the search for a key, and has the memory fetch its place in the
   * meantime.
   */
  [[nodiscard]] auto prepare(const T& key) const -> Prepared {
    const Prepared prepared{key, hash(key)};
    if (!m_slots.empty()) {
      fetch(m_slots[prepared.hash & (m_slots.size() - 1)]);
    }
    return prepared;
  }

  /** The id of a key, which gets the next one if it is new. */
  auto add(const Prepared& prepared) -> LocalId {
    if (m_size * 4 >= m_slots.size() * 3) {
      grow();
    }

    auto& slot = m_slots[probe(prepared)];
    if (slot.id == InvalidLocalId) {
      slot.key = prepared.key;
      slot.id = static_cast<LocalId>(m_size);
      ++m_size;
    }
    return slot.id;
  }

  auto add(const T& key) -> LocalId { return add(Prepared{key, hash(key)}); }

  /** The id of a key, or InvalidLocalId if it has none. */
  [[nodiscard]] auto find(const Prepared& prepared) const -> LocalId {
    return m_slots.empty() ? InvalidLocalId : m_slots[probe(prepared)].id;
  }

  [[nodiscard]] auto find(const T& key) const -> LocalId { return find(Prepared{key, hash(key)}); }

  /** Adds the keys of a list. */
  void addAll(const std::vector<T>& keys) {
    reserve(m_size + keys.size());
    forPrepared(keys, [&](Size /*place*/, const Prepared& key) { add(key); });
  }

  /** The ids of the keys of a list, each as find() gives it. */
  [[nodiscard]] auto findAll(const std::vector<T>& keys) const -> std::vector<LocalId> {
    std::vector<LocalId> ids(keys.size());
    forPrepared(keys, [&](Size place, const Prepared& key) { ids[place] = find(key); });
    return ids;
  }

  [[nodiscard]] auto size() const -> Size { return m_size; }

  void clear() {
    m_slots.clear();
    m_slots.shrink_to_fit();
    m_size = 0;
  }

  /** Announces how many keys are going to be added. */
  void reserve(Size keys) {
    Size capacity = MinCapacity;
    while (capacity * 3 < keys * 4) {
      capacity *= 2;
    }
    if (capacity > m_slots.size()) {
      rehash(capacity);
    }
  }

  private:
  static constexpr Size MinCapacity = 1024;

  struct Slot {
    T key{};
    LocalId id{InvalidLocalId};
  };

  // Fibonacci hashing over the ids, which are dense and small.
  static auto mix(Size hash, Size id) -> Size {
    hash = (hash ^ id) * 0x9e3779b97f4a7c15ULL;
    return hash ^ (hash >> 29);
  }

  static auto hash(GlobalId id) -> Size { return mix(0, id); }

  template <typename Id, std::size_t N>
  static auto hash(const std::array<Id, N>& ids) -> Size {
    Size h = 0;
    for (const auto id : ids) {
      h = mix(h, id);
    }
    return h;
  }

  /** Hands the keys of a list to a function one by one, prepared some keys ahead. */
  template <typename F>
  void forPrepared(const std::vector<T>& keys, const F& use) const {
    constexpr Size KeysAtOnce = 32;
    std::array<Prepared, KeysAtOnce> prepared{};
    for (Size first = 0; first < keys.size(); first += KeysAtOnce) {
      const Size count = std::min(KeysAtOnce, keys.size() - first);
      for (Size i = 0; i < count; ++i) {
        prepared[i] = prepare(keys[first + i]);
      }
      for (Size i = 0; i < count; ++i) {
        use(first + i, prepared[i]);
      }
    }
  }

  static void fetch([[maybe_unused]] const Slot& slot) {
#if defined(__GNUC__) || defined(__clang__)
    __builtin_prefetch(&slot);
#endif
  }

  /** The slot holding the key, or the first free slot behind where it would be. */
  [[nodiscard]] auto probe(const Prepared& prepared) const -> Size {
    const Size mask = m_slots.size() - 1;
    Size at = prepared.hash & mask;
    while (m_slots[at].id != InvalidLocalId && m_slots[at].key != prepared.key) {
      at = (at + 1) & mask;
    }
    return at;
  }

  void grow() { rehash(m_slots.empty() ? MinCapacity : m_slots.size() * 2); }

  void rehash(Size capacity) {
    std::vector<Slot> old(capacity);
    old.swap(m_slots);

    for (const auto& slot : old) {
      if (slot.id != InvalidLocalId) {
        m_slots[probe(Prepared{slot.key, hash(slot.key)})] = slot;
      }
    }
  }

  std::vector<Slot> m_slots;
  Size m_size{0};
};

} // namespace PUML::internal

#endif // PUML_LOCALIDMAP_H

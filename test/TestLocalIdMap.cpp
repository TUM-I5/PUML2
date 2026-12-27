// SPDX-FileCopyrightText: 2026 Technical University of Munich
//
// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "DownElement.h"
#include "LocalIdMap.h"
#include "Types.h"
#include "VertexElementMap.h"

namespace {

using PUML::GlobalId;
using PUML::InvalidLocalId;
using PUML::LocalId;
using PUML::internal::LocalIdMap;
using PUML::internal::VertexElementMap;

/// Ids that lie far apart, as those of the vertices of a part of a mesh do.
auto keyOf(LocalId i) -> GlobalId { return GlobalId{1} << 33 | GlobalId{i} * 4096; }

TEST(LocalIdMap, CountsUpInTheOrderOfTheKeys) {
  constexpr LocalId Keys = 5000;

  LocalIdMap<GlobalId> map;
  EXPECT_EQ(map.find(keyOf(0)), InvalidLocalId);
  for (LocalId i = 0; i < Keys; ++i) {
    EXPECT_EQ(map.add(keyOf(i)), i);
    // a key that is there already keeps its id
    EXPECT_EQ(map.add(keyOf(i / 2)), i / 2);
  }
  EXPECT_EQ(map.size(), Keys);

  for (LocalId i = 0; i < Keys; ++i) {
    EXPECT_EQ(map.find(keyOf(i)), i);
    EXPECT_EQ(map.find(keyOf(i) + 1), InvalidLocalId);
  }

  map.clear();
  EXPECT_EQ(map.size(), 0);
  EXPECT_EQ(map.find(keyOf(0)), InvalidLocalId);
}

/// A prepared key stays right while the table grows and its place moves.
TEST(LocalIdMap, PreparedKeysOutliveTheGrowthOfTheTable) {
  constexpr LocalId Keys = 5000;

  for (const PUML::Size reserved : {0, 10, 5000, 50000}) {
    LocalIdMap<GlobalId> map;
    map.reserve(reserved);

    std::vector<LocalIdMap<GlobalId>::Prepared> prepared;
    prepared.reserve(Keys);
    for (LocalId i = 0; i < Keys; ++i) {
      prepared.push_back(map.prepare(keyOf(i)));
    }
    for (LocalId i = 0; i < Keys; ++i) {
      EXPECT_EQ(map.find(prepared[i]), InvalidLocalId);
      EXPECT_EQ(map.add(prepared[i]), i);
    }

    // announcing more keys keeps those that are there
    map.reserve(4 * Keys);
    for (LocalId i = 0; i < Keys; ++i) {
      EXPECT_EQ(map.find(prepared[i]), i);
    }
  }
}

/// Lists are added and found as their keys one by one would be, also where a
/// list is not a whole number of the pieces it is taken in.
TEST(LocalIdMap, TakesListsOfKeys) {
  using Key = std::array<GlobalId, 3>;

  for (const LocalId count : {0, 1, 31, 32, 33, 5000}) {
    std::vector<Key> keys;
    keys.reserve(count + 1);
    for (LocalId i = 0; i < count; ++i) {
      keys.push_back({keyOf(i / 2), keyOf(i), PUML::InvalidGlobalId});
    }

    LocalIdMap<Key> map;
    EXPECT_EQ(map.findAll(keys), std::vector<LocalId>(count, InvalidLocalId));
    map.addAll(keys);
    // a second time, the keys are there already
    map.addAll(keys);
    EXPECT_EQ(map.size(), count);

    std::reverse(keys.begin(), keys.end());
    keys.push_back({keyOf(count), keyOf(0), keyOf(0)});
    const auto ids = map.findAll(keys);
    ASSERT_EQ(ids.size(), count + 1);
    for (LocalId i = 0; i < count; ++i) {
      EXPECT_EQ(ids[i], count - 1 - i);
    }
    EXPECT_EQ(ids.back(), InvalidLocalId);
  }
}

TEST(LocalIdMap, ElementsAreFoundByTheirVerticesInAnyOrder) {
  using Vertices = std::array<LocalId, 3>;

  VertexElementMap<3> map;
  EXPECT_EQ(map.add(Vertices{7, 3, 5}), 0);
  EXPECT_EQ(map.add(Vertices{7, 3, 6}), 1);
  EXPECT_EQ(map.add(map.prepare(Vertices{5, 7, 3})), 0);

  Vertices vertices{3, 6, 7};
  do {
    EXPECT_EQ(map.find(vertices), 1);
  } while (std::next_permutation(vertices.begin(), vertices.end()));
  EXPECT_EQ(map.find(Vertices{3, 5, 6}), InvalidLocalId);
  EXPECT_EQ(map.size(), 2);
}

template <std::size_t N>
void checkSort(std::array<LocalId, N> sorted) {
  auto permuted = sorted;
  do {
    auto values = permuted;
    PUML::internal::exchangeSort<LocalId, N>(values.data());
    EXPECT_EQ(values, sorted);
  } while (std::next_permutation(permuted.begin(), permuted.end()));
}

TEST(LocalIdMap, KeysAreSorted) {
  checkSort<1>({4});
  checkSort<2>({1, 9});
  checkSort<3>({1, 1, 2});
  checkSort<4>({0, 3, 3, InvalidLocalId});
  checkSort<6>({0, 1, 2, 3, 4, 5});
}

} // namespace

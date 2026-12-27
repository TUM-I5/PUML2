// SPDX-FileCopyrightText: 2026 Technical University of Munich
//
// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include "DataHandle.h"
#include "Downward.h"
#include "PUML.h"
#include "PumlTest.h"
#include "Topology.h"
#include "Types.h"
#include "Upward.h"

namespace {

using namespace puml::test;

/// Repartitions a cube mesh and checks that the cell data travelled with its
/// cell and that the topology is unchanged.
void checkRepartition(int n, const std::vector<int>& (*assign)(std::size_t, int, int)) {
  const int rank = commRank();
  const int procs = commSize();
  const auto mesh = makeCubeMesh(n);
  const auto cells = evenSplit(mesh.numCells, rank, procs);

  PUML::TETPUML puml;
  feed(puml, mesh, cells, evenSplit(mesh.numVertices, rank, procs));

  // Two arrays whose values are derived from the same cell identity.
  std::vector<PUML::GlobalId> identity(cells.size);
  std::vector<PUML::GlobalId> derived(cells.size);
  for (std::size_t i = 0; i < cells.size; ++i) {
    identity[i] = cells.offset + i;
    derived[i] = 2 * (cells.offset + i) + 1;
  }
  puml.addDataArray<PUML::GlobalId>("identity", identity.data(), PUML::CELL, {});
  puml.addDataArray<PUML::GlobalId>("derived", derived.data(), PUML::CELL, {});

  const auto& target = assign(cells.size, rank, procs);
  puml.partition(target.data());
  puml.generateMesh();

  const auto counts = measure(puml);
  EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
  EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
  EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces());
  EXPECT_EQ(counts.euler(), 1);

  // Every cell is still there exactly once, and its two arrays still belong
  // together.
  const auto movedIdentity = puml.data(puml.find<PUML::GlobalId>("identity", PUML::CELL));
  const auto movedDerived = puml.data(puml.find<PUML::GlobalId>("derived", PUML::CELL));

  const std::vector<PUML::GlobalId> local(movedIdentity.begin(), movedIdentity.end());
  for (std::size_t i = 0; i < movedIdentity.size(); ++i) {
    EXPECT_EQ(movedDerived[i], 2 * movedIdentity[i] + 1) << "cell " << i;
  }

  auto all = gather(local);
  std::sort(all.begin(), all.end());
  EXPECT_EQ(all.size(), mesh.numCells);
  EXPECT_TRUE(isContiguousFromZero(all));
}

/// Keeps every cell where it is.
auto keep(std::size_t size, int rank, int /*procs*/) -> const std::vector<int>& {
  static thread_local std::vector<int> target;
  target.assign(size, rank);
  return target;
}

/// Spreads the cells of every rank over all ranks, round robin.
auto scatter(std::size_t size, int /*rank*/, int procs) -> const std::vector<int>& {
  static thread_local std::vector<int> target;
  target.resize(size);
  for (std::size_t i = 0; i < size; ++i) {
    target[i] = static_cast<int>(i % procs);
  }
  return target;
}

/// Moves everything onto the last rank.
auto collect(std::size_t size, int /*rank*/, int procs) -> const std::vector<int>& {
  static thread_local std::vector<int> target;
  target.assign(size, procs - 1);
  return target;
}

TEST(Partition, IdentityKeepsTheMesh) { checkRepartition(3, keep); }

TEST(Partition, ScatteringPreservesTheMesh) { checkRepartition(3, scatter); }

TEST(Partition, CollectingOnOneRankPreservesTheMesh) { checkRepartition(3, collect); }

using VertexIds = std::set<PUML::GlobalId>;

template <PUML::TopoType Topo>
auto verticesOfFaces(const PUML::PUML<Topo>& puml) -> std::vector<VertexIds> {
  std::vector<VertexIds> all;
  for (const auto& face : puml.faces()) {
    const auto [vertices, count] = PUML::Downward::vertices(puml, face);
    auto& ids = all.emplace_back();
    for (unsigned int i = 0; i < count; ++i) {
      ids.insert(puml.vertices()[vertices.at(i)].gid());
    }
  }
  return all;
}

template <PUML::TopoType Topo>
auto verticesOfEdges(const PUML::PUML<Topo>& puml) -> std::vector<VertexIds> {
  std::vector<VertexIds> all(puml.edges().size());
  for (const auto& vertex : puml.vertices()) {
    for (const auto edge : PUML::Upward::edges(puml, vertex)) {
      all.at(edge).insert(vertex.gid());
    }
  }
  return all;
}

/// The ids of the elements and the ranks that share them, against what all
/// ranks say they have. The vertices of an element tell which one it is.
template <typename T>
void expectIdsAndRanks(const std::vector<T>& elements, const std::vector<VertexIds>& vertices) {
  constexpr std::size_t MostVertices = 4;
  using Key = std::array<PUML::GlobalId, MostVertices>;
  const auto keyOf = [&](std::size_t element) {
    Key key{};
    key.fill(PUML::InvalidGlobalId);
    std::copy(vertices[element].begin(), vertices[element].end(), key.begin());
    return key;
  };

  std::vector<PUML::GlobalId> mine;
  for (std::size_t i = 0; i < elements.size(); ++i) {
    mine.push_back(commRank());
    mine.push_back(elements[i].gid());
    const auto key = keyOf(i);
    mine.insert(mine.end(), key.begin(), key.end());
  }

  struct Seen {
    std::vector<int> ranks;
    std::set<PUML::GlobalId> ids;
  };
  std::map<Key, Seen> seen;
  const auto all = gather(mine);
  for (std::size_t i = 0; i < all.size(); i += 2 + MostVertices) {
    Key key{};
    std::copy_n(all.begin() + static_cast<std::ptrdiff_t>(i + 2), MostVertices, key.begin());
    seen[key].ranks.push_back(static_cast<int>(all[i]));
    seen[key].ids.insert(all[i + 1]);
  }

  // An element has one id on all ranks, and the ids of all of them count up
  std::vector<PUML::GlobalId> ids;
  for (const auto& [key, element] : seen) {
    EXPECT_EQ(element.ids.size(), 1);
    ids.insert(ids.end(), element.ids.begin(), element.ids.end());
  }
  std::sort(ids.begin(), ids.end());
  EXPECT_TRUE(isContiguousFromZero(ids));

  for (std::size_t i = 0; i < elements.size(); ++i) {
    auto others = seen[keyOf(i)].ranks;
    others.erase(std::remove(others.begin(), others.end(), commRank()), others.end());
    const auto& shared = elements[i].shared();
    EXPECT_EQ(std::vector<int>(shared.begin(), shared.end()), others);
  }
}

/// With the cells in blocks, most elements are on one rank only. With the cells
/// spread over the ranks, nearly everything below an element is on other ranks
/// as well, but often not the element.
template <PUML::TopoType Topo, typename Mesh>
void checkIdsAndRanks(const Mesh& mesh) {
  const auto cells = evenSplit(mesh.numCells, commRank(), commSize());
  for (const bool spread : {false, true}) {
    PUML::PUML<Topo> puml;
    feed(puml, mesh, cells, evenSplit(mesh.numVertices, commRank(), commSize()));
    if (spread) {
      puml.partition(scatter(cells.size, commRank(), commSize()).data());
    }
    puml.generateMesh();

    expectIdsAndRanks(puml.faces(), verticesOfFaces(puml));
    if constexpr (PUML::internal::Topology<Topo>::dimension() == 3) {
      expectIdsAndRanks(puml.edges(), verticesOfEdges(puml));
    }
  }
}

TEST(Partition, ElementsKnowTheirRanksAndHaveOneId) {
  checkIdsAndRanks<PUML::TETRAHEDRON>(makeCubeMesh(3));
  checkIdsAndRanks<PUML::HEXAHEDRON>(makeHexCubeMesh(3));
  checkIdsAndRanks<PUML::MIXED>(makeHexPyramidMesh(3));
  checkIdsAndRanks<PUML::MIXED>(makeWedgeMesh(3));
  checkIdsAndRanks<PUML::TRIANGLE>(makeSquareMesh(4));
}

} // namespace

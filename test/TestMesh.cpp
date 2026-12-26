// SPDX-FileCopyrightText: 2026 Technical University of Munich
//
// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "CellType.h"
#include "Downward.h"
#include "Neighbor.h"
#include "PUML.h"
#include "PartitionGraph.h"
#include "PumlTest.h"
#include "Topology.h"
#include "Types.h"
#include "Upward.h"

namespace {

using namespace puml::test;

/// Builds a cube mesh in memory and checks the topology PUML derives from it.
void checkCubeMesh(int n, Split (*split)(std::size_t, int, int)) {
  const int rank = commRank();
  const int procs = commSize();
  const auto mesh = makeCubeMesh(n);

  PUML::TETPUML puml;
  feed(puml, mesh, split(mesh.numCells, rank, procs), split(mesh.numVertices, rank, procs));
  puml.generateMesh();

  const auto counts = measure(puml);

  EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
  EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
  EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces());
  EXPECT_EQ(counts.unusedFaces, 0);

  // A tetrahedral mesh filling a ball is contractible.
  EXPECT_EQ(counts.euler(), 1);

  // Every face is used by four cell-face slots in total, counting each interior
  // face twice.
  EXPECT_EQ(2 * counts.faces - counts.boundaryFaces, 4 * counts.cells);

  // The global ids of each entity kind are unique and gapless.
  for (const auto& gids :
       {allGids(puml.faces()), allGids(puml.edges()), allGids(puml.vertices())}) {
    EXPECT_TRUE(isContiguousFromZero(gids));
  }
}

TEST(Mesh, InMemoryCubeEvenSplit) {
  checkCubeMesh(2, evenSplit);
  checkCubeMesh(4, evenSplit);
}

TEST(Mesh, InMemoryCubeLopsidedSplit) {
  checkCubeMesh(2, lopsidedSplit);
  checkCubeMesh(4, lopsidedSplit);
}

TEST(Mesh, UpwardListsAreSortedAndFreeOfDuplicates) {
  const auto mesh = makeCubeMesh(3);
  PUML::TETPUML puml;
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));
  puml.generateMesh();

  for (const auto& vertex : puml.vertices()) {
    std::vector<PUML::LocalId> edges;
    PUML::Upward::edges(puml, vertex, edges);
    EXPECT_TRUE(std::is_sorted(edges.begin(), edges.end()));
    EXPECT_EQ(std::set<PUML::LocalId>(edges.begin(), edges.end()).size(), edges.size());
    EXPECT_FALSE(edges.empty());
  }

  for (const auto& edge : puml.edges()) {
    std::vector<PUML::LocalId> faces;
    PUML::Upward::faces(puml, edge, faces);
    EXPECT_TRUE(std::is_sorted(faces.begin(), faces.end()));
    EXPECT_EQ(std::set<PUML::LocalId>(faces.begin(), faces.end()).size(), faces.size());
  }
}

/// The lists from the vertices and the edges upwards, against what the cells
/// say: the vertices they name, and the edges and faces between those.
template <PUML::TopoType Topo>
void expectUpwardListsOfTheCells(const PUML::PUML<Topo>& puml) {
  using Ids = std::set<PUML::LocalId>;
  const auto cellsAt = [&](const auto& element) {
    std::vector<PUML::LocalId> cells;
    PUML::Upward::cells(puml, element, cells);
    return Ids(cells.begin(), cells.end());
  };

  std::vector<Ids> cellsOfVertex(puml.vertices().size());
  std::map<Ids, Ids> facesOfEdge;
  std::map<Ids, Ids> cellsOfEdge;
  for (PUML::LocalId cellId = 0; cellId < puml.cells().size(); ++cellId) {
    const auto& cell = puml.cells()[cellId];
    const auto vertices = PUML::Downward::vertices(puml, cell);
    const auto faces = PUML::Downward::faces(puml, cell);
    const auto& shape = PUML::internal::shapeOf(cell.type());
    for (std::size_t v = 0; v < shape.vertexCount; ++v) {
      cellsOfVertex[vertices[v]].insert(cellId);
    }
    for (std::size_t e = 0; e < shape.edgeCount; ++e) {
      const Ids edge{vertices[shape.edgeVertices[e][0]], vertices[shape.edgeVertices[e][1]]};
      cellsOfEdge[edge].insert(cellId);
      for (const auto side : shape.edgeFaces[e]) {
        facesOfEdge[edge].insert(faces[side]);
      }
    }
  }

  std::vector<Ids> verticesOfEdge(puml.edges().size());
  for (PUML::LocalId vertexId = 0; vertexId < puml.vertices().size(); ++vertexId) {
    const auto& vertex = puml.vertices()[vertexId];
    EXPECT_EQ(cellsAt(vertex), cellsOfVertex[vertexId]);
    for (const auto edge : PUML::Upward::edges(puml, vertex)) {
      verticesOfEdge.at(edge).insert(vertexId);
    }
  }

  EXPECT_EQ(puml.edges().size(), facesOfEdge.size());
  for (PUML::LocalId edgeId = 0; edgeId < puml.edges().size(); ++edgeId) {
    const auto& edge = puml.edges()[edgeId];
    const auto& vertices = verticesOfEdge[edgeId];
    EXPECT_EQ(vertices.size(), 2);
    const auto faces = PUML::Upward::faces(puml, edge);
    EXPECT_EQ(Ids(faces.begin(), faces.end()), facesOfEdge[vertices]);
    EXPECT_EQ(cellsAt(edge), cellsOfEdge[vertices]);
  }
}

TEST(Mesh, UpwardListsAreThoseOfTheCells) {
  const auto check = [](auto puml, const auto& mesh) {
    feed(puml,
         mesh,
         evenSplit(mesh.numCells, commRank(), commSize()),
         evenSplit(mesh.numVertices, commRank(), commSize()));
    puml.generateMesh();
    expectUpwardListsOfTheCells(puml);
  };
  check(PUML::TETPUML{}, makeCubeMesh(3));
  check(PUML::HEXPUML{}, makeHexCubeMesh(3));
  check(PUML::MIXEDPUML{}, makeMixedMesh(3));
}

/// Every cell reached upwards from an edge has to be a real cell that the edge
/// belongs to.
/// A two-dimensional mesh: its faces are edges, it has no edge entities, and
/// its vertices still carry three coordinates.
TEST(Mesh, InMemorySquare) {
  for (const int n : {2, 4}) {
    const auto mesh = makeSquareMesh(n);
    PUML::PUML<PUML::TRIANGLE> puml;
    feed(puml,
         mesh,
         evenSplit(mesh.numCells, commRank(), commSize()),
         evenSplit(mesh.numVertices, commRank(), commSize()));
    puml.generateMesh();

    const auto counts = measure(puml);

    EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
    EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
    EXPECT_EQ(counts.faces, mesh.numFaces());
    EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces());
    EXPECT_EQ(counts.unusedFaces, 0);
    EXPECT_EQ(counts.edges, 0) << "a two-dimensional mesh has no edge entities";

    // Euler in two dimensions, where a face is an edge of the mesh.
    EXPECT_EQ(counts.vertices - counts.faces + counts.cells, 1);

    // A triangle has three edges, an interior one shared by two cells.
    EXPECT_EQ(2 * counts.faces - counts.boundaryFaces, 3 * counts.cells);

    EXPECT_TRUE(isContiguousFromZero(allGids(puml.faces())));
    EXPECT_TRUE(isContiguousFromZero(allGids(puml.vertices())));

    // The third coordinate survives the distribution.
    for (const auto& vertex : puml.vertices()) {
      EXPECT_DOUBLE_EQ(vertex.coordinate()[2], 0.0);
      EXPECT_GE(vertex.coordinate()[0], 0.0);
      EXPECT_LE(vertex.coordinate()[0], static_cast<double>(n));
    }
  }
}

/// Walking up from a vertex in two dimensions goes straight to the cells.
TEST(Mesh, TwoDimensionalUpward) {
  const auto mesh = makeSquareMesh(3);
  PUML::PUML<PUML::TRIANGLE> puml;
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));
  puml.generateMesh();

  for (const auto& vertex : puml.vertices()) {
    std::vector<PUML::LocalId> cells;
    PUML::Upward::cells(puml, vertex, cells);

    EXPECT_FALSE(cells.empty());
    EXPECT_TRUE(std::is_sorted(cells.begin(), cells.end()));
    for (const auto cell : cells) {
      EXPECT_NE(cell, PUML::InvalidLocalId);
      EXPECT_LT(cell, puml.cells().size());
    }
  }
}

/// A mesh of hexahedra and tetrahedra at once.
TEST(Mesh, InMemoryMixed) {
  for (const int n : {2, 3}) {
    const auto mesh = makeMixedMesh(n);
    PUML::MIXEDPUML puml;
    feed(puml,
         mesh,
         evenSplit(mesh.numCells, commRank(), commSize()),
         evenSplit(mesh.numVertices, commRank(), commSize()));
    puml.generateMesh();

    const auto counts = measure(puml);

    EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
    EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
    EXPECT_EQ(counts.faces, mesh.numFaces);
    EXPECT_EQ(counts.edges, mesh.numEdges);
    EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces);
    EXPECT_EQ(counts.unusedFaces, 0);

    // Two blocks that do not touch, so the characteristic counts twice.
    EXPECT_EQ(counts.euler(), 2);

    // Six faces per hexahedron and four per tetrahedron, interior ones twice.
    EXPECT_EQ(2 * counts.faces - counts.boundaryFaces,
              6 * static_cast<std::int64_t>(mesh.numHexCells) +
                  4 * static_cast<std::int64_t>(mesh.numTetCells));

    for (const auto& gids : {allGids(puml.faces()), allGids(puml.edges())}) {
      EXPECT_TRUE(isContiguousFromZero(gids));
    }
  }
}

/// Hexahedra and pyramids that share faces: the base of a pyramid is a face of
/// the hexahedron it replaces, so the mesh stays conforming across the two
/// kinds.
TEST(Mesh, InMemoryConformingHexPyramid) {
  for (const int n : {2, 3}) {
    const auto mesh = makeHexPyramidMesh(n);
    PUML::MIXEDPUML puml;
    feed(puml,
         mesh,
         evenSplit(mesh.numCells, commRank(), commSize()),
         evenSplit(mesh.numVertices, commRank(), commSize()));
    puml.generateMesh();

    const auto counts = measure(puml);

    EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
    EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
    EXPECT_EQ(counts.faces, mesh.numFaces);
    EXPECT_EQ(counts.edges, mesh.numEdges);
    EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces);
    EXPECT_EQ(counts.unusedFaces, 0);
    EXPECT_EQ(counts.euler(), 1) << "one connected body";

    EXPECT_GT(mesh.numHexCells, 0U);
    EXPECT_GT(mesh.numPyramidCells, 0U);

    // Faces of three and of four vertices sit in the same mesh.
    std::int64_t triangles = 0;
    std::int64_t quadrilaterals = 0;
    for (const auto& face : puml.faces()) {
      if (face.vertexCount() == 3) {
        ++triangles;
      } else {
        EXPECT_EQ(face.vertexCount(), 4U);
        ++quadrilaterals;
      }
    }
    EXPECT_GT(globalSum(triangles), 0);
    EXPECT_GT(globalSum(quadrilaterals), 0);
  }
}

/// A triangular mesh extruded into wedges. Every cell has faces of both kinds.
TEST(Mesh, InMemoryWedges) {
  for (const int n : {2, 3}) {
    const auto mesh = makeWedgeMesh(n);
    PUML::MIXEDPUML puml;
    feed(puml,
         mesh,
         evenSplit(mesh.numCells, commRank(), commSize()),
         evenSplit(mesh.numVertices, commRank(), commSize()));
    puml.generateMesh();

    const auto counts = measure(puml);

    EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
    EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
    EXPECT_EQ(counts.faces, mesh.numFaces);
    EXPECT_EQ(counts.edges, mesh.numEdges);
    EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces);
    EXPECT_EQ(counts.unusedFaces, 0);
    EXPECT_EQ(counts.euler(), 1);
  }
}

/// A triangular face and a quadrilateral one never match, however their keys
/// are padded.
TEST(Mesh, MixedFacesDoNotMatchAcrossKinds) {
  const auto mesh = makeMixedMesh(2);
  PUML::MIXEDPUML puml;
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));
  puml.generateMesh();

  // Every face belongs to cells of one kind only.
  const auto types = puml.cellTypes();
  for (const auto& face : puml.faces()) {
    const auto adjacent = PUML::Upward::cells(puml, face);
    if (adjacent[1] != PUML::InvalidLocalId) {
      EXPECT_EQ(types[adjacent[0]], types[adjacent[1]]);
    }
  }
}

/// The same invariants on a hexahedral mesh.
TEST(Mesh, InMemoryHexCube) {
  for (const int n : {2, 3}) {
    const auto mesh = makeHexCubeMesh(n);
    PUML::HEXPUML puml;
    feed(puml,
         mesh,
         evenSplit(mesh.numCells, commRank(), commSize()),
         evenSplit(mesh.numVertices, commRank(), commSize()));
    puml.generateMesh();

    const auto counts = measure(puml);

    EXPECT_EQ(counts.cells, static_cast<std::int64_t>(mesh.numCells));
    EXPECT_EQ(counts.vertices, static_cast<std::int64_t>(mesh.numVertices));
    EXPECT_EQ(counts.boundaryFaces, mesh.numBoundaryFaces());
    EXPECT_EQ(counts.unusedFaces, 0);
    EXPECT_EQ(counts.euler(), 1);

    // A hexahedron has six faces, an interior one shared by two cells.
    EXPECT_EQ(2 * counts.faces - counts.boundaryFaces, 6 * counts.cells);
    EXPECT_EQ(counts.faces, std::int64_t{3} * n * n * (n + 1));
    EXPECT_EQ(counts.edges, std::int64_t{3} * n * (n + 1) * (n + 1));

    for (const auto& gids : {allGids(puml.faces()), allGids(puml.edges())}) {
      EXPECT_TRUE(isContiguousFromZero(gids));
    }
  }
}

TEST(Mesh, UpwardCellsAreValid) {
  const auto mesh = makeCubeMesh(3);
  PUML::TETPUML puml;
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));
  puml.generateMesh();

  for (const auto& edge : puml.edges()) {
    std::vector<PUML::LocalId> cells;
    PUML::Upward::cells(puml, edge, cells);

    EXPECT_FALSE(cells.empty());
    for (const auto cell : cells) {
      EXPECT_NE(cell, PUML::InvalidLocalId);
      EXPECT_LT(cell, puml.cells().size());
    }
  }

  for (const auto& face : puml.faces()) {
    std::array<PUML::LocalId, 2> adjacent{};
    PUML::Upward::cells(puml, face, adjacent.data());
    EXPECT_NE(adjacent[0], PUML::InvalidLocalId);
    EXPECT_LT(adjacent[0], puml.cells().size());
    if (adjacent[1] != PUML::InvalidLocalId) {
      EXPECT_LT(adjacent[1], puml.cells().size());
      EXPECT_NE(adjacent[0], adjacent[1]);
    }
  }
}

/// Walking down to a face and back up has to find the cell again.
TEST(Mesh, DownwardAndUpwardAgree) {
  const auto mesh = makeCubeMesh(3);
  PUML::TETPUML puml;
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));
  puml.generateMesh();

  for (unsigned int cell = 0; cell < puml.cells().size(); ++cell) {
    std::array<PUML::LocalId, 4> faces{};
    PUML::Downward::faces(puml, puml.cells()[cell], faces.data());

    for (const auto face : faces) {
      std::array<PUML::LocalId, 2> adjacent{};
      PUML::Upward::cells(puml, puml.faces()[face], adjacent.data());
      EXPECT_TRUE(adjacent[0] == cell || adjacent[1] == cell)
          << "cell " << cell << " is missing from face " << face;
    }
  }
}

/// The cells of both meshes, the second one moved away from the first. Only the cells and
/// vertices are joined, not the counts of faces and edges.
auto join(MixedMesh first, const MixedMesh& second) -> MixedMesh {
  const auto offset = static_cast<PUML::GlobalId>(first.numVertices);
  for (const auto vertex : second.connect) {
    first.connect.push_back(vertex + offset);
  }
  first.types.insert(first.types.end(), second.types.begin(), second.types.end());
  for (std::size_t i = 0; i < second.geometry.size(); ++i) {
    first.geometry.push_back(second.geometry[i] + (i % 3 == 1 ? 100.0 : 0.0));
  }
  first.numCells += second.numCells;
  first.numVertices += second.numVertices;
  return first;
}

/// Hexahedra, tetrahedra, pyramids and wedges.
auto makeAllKindsMesh() -> MixedMesh {
  return join(join(makeMixedMesh(2), makeHexPyramidMesh(2)), makeWedgeMesh(2));
}

auto feedAllKinds(PUML::MIXEDPUML& puml) -> MixedMesh {
  auto mesh = makeAllKindsMesh();
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));
  puml.generateMesh();
  return mesh;
}

/// A cell tells its kind: the one it was given in a mixed mesh, the kind of the mesh otherwise.
TEST(Mesh, CellsKnowTheirKind) {
  const auto cube = makeCubeMesh(2);
  PUML::TETPUML tetrahedra;
  feed(tetrahedra,
       cube,
       evenSplit(cube.numCells, commRank(), commSize()),
       evenSplit(cube.numVertices, commRank(), commSize()));
  tetrahedra.generateMesh();
  for (const auto& cell : tetrahedra.cells()) {
    EXPECT_EQ(cell.type(), PUML::CellType::Tetrahedron);
  }

  PUML::MIXEDPUML puml;
  const auto mesh = feedAllKinds(puml);
  std::array<std::int64_t, 4> kinds{};
  for (const auto& cell : puml.cells()) {
    EXPECT_EQ(static_cast<std::uint8_t>(cell.type()), mesh.types[cell.gid()]);
    switch (cell.type()) {
    case PUML::CellType::Tetrahedron:
      ++kinds[0];
      break;
    case PUML::CellType::Pyramid:
      ++kinds[1];
      break;
    case PUML::CellType::Wedge:
      ++kinds[2];
      break;
    default:
      ++kinds[3];
      break;
    }
  }
  for (const auto count : kinds) {
    EXPECT_GT(globalSum(count), 0);
  }
}

/// Walking down from a cell of any kind finds as many faces as the kind has, each as wide as its
/// side of the cell, and walking back up finds the cell again. The rest of the array is invalid.
TEST(Mesh, DownwardAndUpwardAgreeForMixedCells) {
  PUML::MIXEDPUML puml;
  feedAllKinds(puml);

  for (unsigned int c = 0; c < puml.cells().size(); ++c) {
    const auto& cell = puml.cells()[c];
    const auto& shape = PUML::internal::shapeOf(cell.type());
    const auto vertices = PUML::Downward::vertices(puml, cell);
    const auto faces = PUML::Downward::faces(puml, cell);

    for (unsigned int f = 0; f < faces.size(); ++f) {
      if (f >= shape.faceCount) {
        EXPECT_EQ(faces[f], PUML::InvalidLocalId) << "cell " << c << ", side " << f;
        continue;
      }
      ASSERT_NE(faces[f], PUML::InvalidLocalId) << "cell " << c << ", side " << f;
      const auto& face = puml.faces()[faces[f]];
      EXPECT_EQ(face.vertexCount(), shape.faceVertexCount[f]);

      std::array<PUML::LocalId, 2> adjacent{};
      PUML::Upward::cells(puml, face, adjacent.data());
      EXPECT_TRUE(adjacent[0] == c || adjacent[1] == c) << "cell " << c << ", side " << f;
      EXPECT_EQ(PUML::Downward::faceSide(puml, cell, faces[f]), static_cast<int>(f));

      std::array<PUML::LocalId, PUML::internal::MaxFaceVertices> sideVertices{};
      PUML::Downward::faceVertices(puml, cell, f, sideVertices.data());
      for (unsigned int k = 0; k < sideVertices.size(); ++k) {
        EXPECT_EQ(sideVertices[k],
                  k < shape.faceVertexCount[f] ? vertices[shape.faceVertices[f][k]]
                                               : PUML::InvalidLocalId);
      }
    }

    std::vector<PUML::LocalId> own(faces.begin(), faces.begin() + shape.faceCount);
    std::sort(own.begin(), own.end());
    EXPECT_EQ(std::unique(own.begin(), own.end()), own.end()) << "cell " << c;
  }
}

/// The global ids of the vertices of a cell of any kind; the rest of the array is invalid.
TEST(Mesh, GlobalVerticesOfMixedCells) {
  PUML::MIXEDPUML puml;
  feedAllKinds(puml);

  for (const auto& cell : puml.cells()) {
    const auto& shape = PUML::internal::shapeOf(cell.type());
    const auto vertices = PUML::Downward::vertices(puml, cell);
    std::array<PUML::GlobalId, PUML::internal::MaxCellVertices> gids{};
    PUML::Downward::gvertices(puml, cell, gids.data());
    for (unsigned int k = 0; k < gids.size(); ++k) {
      EXPECT_EQ(gids[k],
                k < shape.vertexCount ? puml.vertices()[vertices[k]].gid() : PUML::InvalidGlobalId);
    }
  }
}

/// A neighbour across a face of a cell of any kind has the cell as a neighbour, and every face
/// between two cells of this rank joins two neighbours. A cell has no neighbours beyond its
/// faces.
TEST(Mesh, NeighborsOfMixedCells) {
  PUML::MIXEDPUML puml;
  feedAllKinds(puml);

  std::int64_t links = 0;
  for (unsigned int c = 0; c < puml.cells().size(); ++c) {
    const auto& shape = PUML::internal::shapeOf(puml.cells()[c].type());
    const auto neighbors = PUML::Neighbor::face(puml, c);
    for (unsigned int f = 0; f < neighbors.size(); ++f) {
      if (f >= shape.faceCount) {
        EXPECT_EQ(neighbors[f], PUML::InvalidLocalId) << "cell " << c << ", side " << f;
      } else if (neighbors[f] != PUML::InvalidLocalId) {
        const auto back = PUML::Neighbor::face(puml, neighbors[f]);
        EXPECT_NE(std::find(back.begin(), back.end(), c), back.end()) << "cell " << c;
        ++links;
      }
    }
  }

  std::int64_t inner = 0;
  for (const auto& face : puml.faces()) {
    std::array<PUML::LocalId, 2> adjacent{};
    PUML::Upward::cells(puml, face, adjacent.data());
    inner += static_cast<std::int64_t>(adjacent[0] != PUML::InvalidLocalId &&
                                       adjacent[1] != PUML::InvalidLocalId);
  }
  EXPECT_EQ(links, 2 * inner);
}

/// The coordinates the geometric partitioners get for a cell of any kind: the mean of its
/// vertices.
TEST(Mesh, BarycentersOfMixedCells) {
  PUML::MIXEDPUML puml;
  feedAllKinds(puml);

  std::vector<double> coordinates;
  PUML::PartitionGraph<PUML::MIXED>(puml).geometricCoordinates(coordinates);
  ASSERT_EQ(coordinates.size(), 3 * puml.cells().size());
  for (std::size_t c = 0; c < puml.cells().size(); ++c) {
    const auto& cell = puml.cells()[c];
    const auto& shape = PUML::internal::shapeOf(cell.type());
    const auto vertices = PUML::Downward::vertices(puml, cell);
    for (std::size_t d = 0; d < 3; ++d) {
      double sum = 0;
      for (unsigned int k = 0; k < shape.vertexCount; ++k) {
        sum += puml.vertices()[vertices[k]].coordinate()[d];
      }
      EXPECT_NEAR(coordinates[3 * c + d], sum / shape.vertexCount, 1e-12) << "cell " << c;
    }
  }
}

/// The vertices of a face are those of its side of the first cell that has it, in that order,
/// and they name the face; the rest of the array is invalid.
template <PUML::TopoType Topo>
void checkVerticesOfFaces(const PUML::PUML<Topo>& puml) {
  for (unsigned int f = 0; f < puml.faces().size(); ++f) {
    const auto& face = puml.faces()[f];
    const auto [vertices, count] = PUML::Downward::vertices(puml, face);
    ASSERT_EQ(count, face.vertexCount()) << "face " << f;
    for (unsigned int k = 0; k < vertices.size(); ++k) {
      EXPECT_EQ(vertices[k] == PUML::InvalidLocalId, k >= count) << "face " << f;
    }
    EXPECT_EQ(puml.faceByVertices(vertices), f);

    std::array<PUML::LocalId, 2> adjacent{};
    PUML::Upward::cells(puml, face, adjacent.data());
    const auto& cell = puml.cells()[adjacent[0]];
    std::remove_const_t<decltype(vertices)> side{};
    PUML::Downward::faceVertices(puml,
                                 cell,
                                 static_cast<unsigned int>(PUML::Downward::faceSide(puml, cell, f)),
                                 side.data());
    EXPECT_EQ(side, vertices) << "face " << f;
  }
}

TEST(Mesh, VerticesOfFaces) {
  const auto cube = makeCubeMesh(2);
  PUML::TETPUML tetrahedra;
  feed(tetrahedra,
       cube,
       evenSplit(cube.numCells, commRank(), commSize()),
       evenSplit(cube.numVertices, commRank(), commSize()));
  tetrahedra.generateMesh();
  checkVerticesOfFaces(tetrahedra);

  const auto hexCube = makeHexCubeMesh(2);
  PUML::HEXPUML hexahedra;
  feed(hexahedra,
       hexCube,
       evenSplit(hexCube.numCells, commRank(), commSize()),
       evenSplit(hexCube.numVertices, commRank(), commSize()));
  hexahedra.generateMesh();
  checkVerticesOfFaces(hexahedra);

  PUML::MIXEDPUML mixed;
  feedAllKinds(mixed);
  checkVerticesOfFaces(mixed);
}

/// Rebuilding the mesh from the same input has to give the same result.
TEST(Mesh, GenerateMeshIsRepeatable) {
  const auto mesh = makeCubeMesh(3);
  PUML::TETPUML puml;
  feed(puml,
       mesh,
       evenSplit(mesh.numCells, commRank(), commSize()),
       evenSplit(mesh.numVertices, commRank(), commSize()));

  puml.generateMesh();
  const auto first = measure(puml);
  const auto firstFaceGids = allGids(puml.faces());

  puml.generateMesh();
  const auto second = measure(puml);

  EXPECT_EQ(first.cells, second.cells);
  EXPECT_EQ(first.faces, second.faces);
  EXPECT_EQ(first.edges, second.edges);
  EXPECT_EQ(first.vertices, second.vertices);
  EXPECT_EQ(firstFaceGids, allGids(puml.faces()));
}

} // namespace

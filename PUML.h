// SPDX-FileCopyrightText: 2017-2024 Technical University of Munich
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

#ifndef PUML_PUML_H
#define PUML_PUML_H

#include "CellType.h"
#include "DataBuffer.h"
#include "DataHandle.h"
#include "Error.h"
#include "Exchange.h"
#include "RaggedBuffer.h"
#include "TypeInference.h"
#include "Types.h"
#include "UpwardBuilder.h"
#include <cstddef>
#include <cstring>
#include <exception>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#ifdef USE_MPI
#include <mpi.h>
#endif // USE_MPI

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "utils/logger.h"
#include "utils/stringutils.h"

#include "DownElement.h"
#include "Element.h"
#include "Numbering.h"
#include "Topology.h"
#include "VertexElementMap.h"

namespace PUML {

/**
 * Describes how a number of mesh entities (i.e. elements or vertices) is spread
 * over the ranks.
 *
 * Two layouts are supported. An even split gives E/R+1 entities to the first
 * E%R of the R ranks and E/R entities to the remaining ones. An explicit split
 * is described by the entity offset of every rank, and lets a rank hold any
 * number of entities, including none.
 */
class Distributor {
  public:
  Distributor() = delete;

  /**
   * Creates an even split of newNumEntities entities over newNumRanks ranks.
   */
  Distributor(GlobalId newNumEntities, int newNumRanks)
      : numEntities(newNumEntities), numRanks(newNumRanks), entitiesPerRank(numEntities / numRanks),
        missingEntities(numEntities % numRanks) {
    assert(numRanks > 0);
  }

  /**
   * Creates an explicit split from the entity offset of every rank, followed by
   * the total number of entities. newOffsets therefore holds one entry more
   * than there are ranks, in ascending order.
   */
  explicit Distributor(std::vector<GlobalId> newOffsets)
      : numEntities(newOffsets.back()), numRanks(static_cast<int>(newOffsets.size()) - 1),
        entitiesPerRank(0), missingEntities(0), offsets(std::move(newOffsets)) {
    assert(numRanks > 0);
    assert(std::is_sorted(offsets.begin(), offsets.end()));
  }

#ifdef USE_MPI
  /**
   * Creates an explicit split by gathering the entity count of every rank.
   */
  static auto fromLocalSize(GlobalId localSize, MPI_Comm comm) -> Distributor {
    int procs = 1;
    MPI_Comm_size(comm, &procs);

    std::vector<GlobalId> newOffsets(static_cast<Size>(procs) + 1);
    newOffsets[0] = 0;
    MPI_Allgather(&localSize,
                  1,
                  MPITypeInfer<GlobalId>::type(),
                  newOffsets.data() + 1,
                  1,
                  MPITypeInfer<GlobalId>::type(),
                  comm);
    for (Size i = 1; i < newOffsets.size(); ++i) {
      newOffsets[i] += newOffsets[i - 1];
    }
    return Distributor(std::move(newOffsets));
  }
#endif // USE_MPI

  /**
   * Gives the offset and size of data where the rank should read data.
   */
  [[nodiscard]] auto offsetAndSize(int rank) const -> std::pair<GlobalId, GlobalId> {
    assert(rank >= 0 && rank < numRanks);
    const auto index = static_cast<Size>(rank);
    if (!offsets.empty()) {
      return {offsets[index], offsets[index + 1] - offsets[index]};
    }

    const auto rankId = static_cast<GlobalId>(rank);
    GlobalId offset = 0;
    GlobalId size = 0;
    if (rankId < missingEntities) {
      offset = rankId * (entitiesPerRank + 1);
      size = std::min(entitiesPerRank + 1, numEntities - offset);
    } else {
      offset =
          missingEntities * (entitiesPerRank + 1) + (rankId - missingEntities) * entitiesPerRank;
      size = std::min(entitiesPerRank, numEntities - offset);
    }
    assert(offset + size <= numEntities);
    return {offset, size};
  }

  /**
   * Gives the rank, which has read the entity with the given globalId.
   */
  [[nodiscard]] auto rankOfEntity(GlobalId globalId) const -> int {
    assert(globalId < numEntities);
    if (!offsets.empty()) {
      const auto it = std::upper_bound(offsets.begin(), offsets.end(), globalId);
      assert(it != offsets.begin());
      return static_cast<int>(std::distance(offsets.begin(), it)) - 1;
    }

    GlobalId rank = 0;
    if (globalId < missingEntities * (entitiesPerRank + 1)) {
      rank = globalId / (entitiesPerRank + 1);
    } else {
      rank =
          (globalId - missingEntities * (entitiesPerRank + 1)) / entitiesPerRank + missingEntities;
    }
    assert(rank < static_cast<GlobalId>(numRanks));
    return static_cast<int>(rank);
  }

  /**
   * Gives the local id of a mesh entity for the given globalId.
   */
  [[nodiscard]] auto globalToLocalId(int rank, GlobalId globalId) const -> GlobalId {
    assert(globalId < numEntities);
    auto [offset, size] = offsetAndSize(rank);
    assert(globalId >= offset);
    assert(globalId < offset + size);
    return globalId - offset;
  }

  /**
   * Gives the total number of entities over all ranks.
   */
  [[nodiscard]] auto totalSize() const -> GlobalId { return numEntities; }

  private:
  GlobalId numEntities;
  int numRanks;
  GlobalId entitiesPerRank;
  GlobalId missingEntities;

  /** The entity offsets of an explicit split; empty for an even split */
  std::vector<GlobalId> offsets;
};

/**
 * @todo Handle non-MPI case correct
 */
template <TopoType Topo>
class PUML {
  public:
  /** The cell type from the file */
  using ocell_t = std::array<GlobalId, internal::Topology<Topo>::cellvertices()>;

  /** The vertex type from the file */
  /**
   * The position of a vertex. A mesh of any dimension is placed in space, so a
   * position is always three numbers.
   */
  using overtex_t = std::array<double, 3>;

  /** Internal cell type */
  using cell_t = Cell<Topo>;

  /** Internal face type */
  using face_t = Face;

  /** Internal edge type */
  using edge_t = Edge;

  /** Internal vertex type */
  using vertex_t = Vertex<Topo>;

  private:
#ifdef USE_MPI
  MPI_Comm m_comm{MPI_COMM_WORLD};
#endif // USE_MPI

  /** The original number of cells/vertices on each node */
  std::array<Size, 2> m_originalSize{};

  /** The original number of total cells/vertices */
  std::array<GlobalId, 2> m_originalTotalSize{};

  /**
   * Tells the handles of this mesh from those of another one.
   *
   * A byte of its own, whose address no other live mesh can hold. A counter
   * would need a global to run on, which two threads building a mesh at the
   * same time would race for, and which a library loaded twice would keep two
   * of.
   */
  std::unique_ptr<char> m_identity{new char};

  /** The arrays the mesh is built from, by the part they play */
  DataHandle<GlobalId> m_connectivity;
  DataHandle<double> m_geometry;
  DataHandle<std::uint8_t> m_cellTypes;

  /** How the cells/vertices are spread over the ranks */
  std::array<std::optional<Distributor>, 2> m_distributor{};

  /** The list of all local cells */
  std::vector<cell_t> m_cells;

  /** The list of all local faces */
  std::vector<face_t> m_faces;

  /** List of all local edges */
  std::vector<edge_t> m_edges;

  /** List of all local vertices */
  std::vector<vertex_t> m_vertices;

  /** Mapping from global vertex ids to local vertex ids */
  internal::LocalIdMap<GlobalId> m_verticesg2l;

  /** Maps from local vertex ids to to a local face ids */
  internal::VertexElementMap<internal::Topology<Topo>::facevertices()> m_v2f;

  /** Maps from local vertex ids to local edge ids */
  internal::VertexElementMap<2> m_v2e;

  /** One vertex data array, as it was handed over and as it is spread out */
  struct VertexData {
    internal::DataBuffer original;
    internal::DataBuffer distributed;
  };

  /** User cell data */
  std::vector<internal::DataBuffer> m_cellData;

  /** User cell data that holds a different number of values per cell */
  std::vector<internal::RaggedBuffer> m_cellRagged;
  std::unordered_map<std::string, std::size_t> m_cellRaggedIndex;

  /** User vertex data */
  std::vector<VertexData> m_vertexData;

  // data names; supersede number indexing
  std::unordered_map<std::string, std::size_t> m_cellDataIndex;

  // data names; supersede number indexing
  std::unordered_map<std::string, std::size_t> m_vertexDataIndex;

  /**
   * Describes the split of the given number of local entities over all ranks.
   */
  [[nodiscard]] auto makeDistributor(std::size_t localSize) const -> Distributor {
#ifdef USE_MPI
    return Distributor::fromLocalSize(localSize, m_comm);
#else  // USE_MPI
    return Distributor(std::vector<GlobalId>{0, localSize});
#endif // USE_MPI
  }

  /**
   * Aborts if the number of entities of the given type is still unknown.
   */
  void requireEntityCount(DataType type) const {
    if (!m_distributor[static_cast<int>(type)].has_value()) {
      throwError("the number of",
                 (type == DataType::Vertex ? "vertices" : "cells"),
                 "has to be known before data can be added; call setSize or inferSize first");
    }
  }

  /**
   * Files a data array under the given name, replacing an array of the same
   * name.
   */
  auto store(const std::string& name, DataType type, internal::DataBuffer&& buffer) -> Size {
    if (type == DataType::Vertex) {
      const auto existing = m_vertexDataIndex.find(name);
      if (existing != m_vertexDataIndex.end()) {
        m_vertexData[existing->second] = VertexData{std::move(buffer), {}};
        return existing->second;
      }
      m_vertexDataIndex[name] = m_vertexData.size();
      m_vertexData.push_back(VertexData{std::move(buffer), {}});
      return m_vertexData.size() - 1;
    }

    const auto existing = m_cellDataIndex.find(name);
    if (existing != m_cellDataIndex.end()) {
      m_cellData[existing->second] = std::move(buffer);
      return existing->second;
    }
    m_cellDataIndex[name] = m_cellData.size();
    m_cellData.push_back(std::move(buffer));
    return m_cellData.size() - 1;
  }

  /**
   * Stops if a handle was not handed out by this mesh. A clone hands out its
   * own, so a handle taken before cloning names an array of the original.
   */
  void requireOwn(bool valid, const void* owner) const {
    if (!valid) {
      throwError("a data handle was used before it named anything");
    }
    if (owner != m_identity.get()) {
      throwError("a data handle of another mesh was used here; rebase() gives the one of this"
                 " mesh that names the same array");
    }
  }

  /// Gives back the same array as a handle of this mesh, without checking.
  template <typename T>
  auto adopt(const DataHandle<T>& handle) const -> DataHandle<T> {
    if (!handle.valid()) {
      return {};
    }
    return DataHandle<T>(handle.m_index, handle.m_type, handle.m_elemCount, m_identity.get());
  }

  /// The array a handle names, as it was handed over.
  template <typename T>
  auto bufferOf(const DataHandle<T>& handle) const -> const internal::DataBuffer& {
    requireOwn(handle.valid(), handle.m_owner);
    return handle.type() == DataType::Vertex ? m_vertexData[handle.m_index].original
                                             : m_cellData[handle.m_index];
  }

  template <typename T>
  auto bufferOf(const DataHandle<T>& handle) -> internal::DataBuffer& {
    requireOwn(handle.valid(), handle.m_owner);
    return handle.type() == DataType::Vertex ? m_vertexData[handle.m_index].original
                                             : m_cellData[handle.m_index];
  }

  public:
  PUML() = default;
  ~PUML() = default;

  PUML(const PUML&) = delete;
  auto operator=(const PUML&) -> PUML& = delete;

  PUML(PUML&&) = default;
  auto operator=(PUML&&) -> PUML& = default;

  /**
   * Copies the mesh input: the entity counts, how they are spread over the
   * ranks, and every data array as it was handed over. The topology is not
   * copied, so generateMesh() has to run on the copy.
   *
   * @return A mesh that holds the same input without reading it again
   */
  [[nodiscard]] auto clone() const -> PUML {
    PUML copy;
#ifdef USE_MPI
    copy.m_comm = m_comm;
#endif // USE_MPI
    copy.m_originalSize = m_originalSize;
    copy.m_originalTotalSize = m_originalTotalSize;
    copy.m_distributor = m_distributor;

    copy.m_cellData = m_cellData;
    copy.m_cellDataIndex = m_cellDataIndex;

    copy.m_vertexData.reserve(m_vertexData.size());
    for (const auto& array : m_vertexData) {
      copy.m_vertexData.push_back(VertexData{array.original, {}});
    }
    copy.m_vertexDataIndex = m_vertexDataIndex;

    // The arrays sit where they sat, but in the copy they are its own.
    copy.m_connectivity = copy.adopt(m_connectivity);
    copy.m_geometry = copy.adopt(m_geometry);
    copy.m_cellTypes = copy.adopt(m_cellTypes);

    return copy;
  }

  /**
   * Reserves the values of a data array and gives write access to them, so that
   * the caller can fill them in place. An array of the same name is replaced.
   *
   * @param name The name to file the array under
   * @param type Whether the array covers cells or vertices
   * @param sizes The shape of the values of a single entity
   * @return The values of numOriginalCells() resp. numOriginalVertices()
   *         entities, each holding the product of sizes values
   */
  template <typename T>
  auto allocateData(const std::string& name,
                    DataType type,
                    const std::vector<size_t>& sizes
#ifdef USE_MPI
                    ,
                    MPI_Datatype mpiType = MPITypeInfer<T>::type()
#endif
                        ) -> DataHandle<T> {
    static_assert(std::is_trivially_copyable_v<T>, "T needs to be trivially copyable");
    static_assert(std::is_trivially_default_constructible_v<T>,
                  "T needs to be trivially default constructible");
    requireEntityCount(type);

    size_t elemSize = 1;
    for (auto size : sizes) {
      elemSize *= size;
    }

    internal::DataBuffer buffer(m_originalSize[static_cast<int>(type)],
                                elemSize,
                                sizeof(T),
                                internal::typeTag<T>()
#ifdef USE_MPI
                                    ,
                                mpiType
#endif // USE_MPI
    );
    const auto index = store(name, type, std::move(buffer));
    return DataHandle<T>(index, type, elemSize, m_identity.get());
  }

  /**
   * Reserves a cell data array that holds the given number of values per cell,
   * and gives write access to it.
   *
   * The values of one cell lie next to each other, and they travel with their
   * cell through partitioning.
   */
  template <typename T>
  auto allocateRaggedData(const std::string& name,
                          const std::vector<Size>& counts
#ifdef USE_MPI
                          ,
                          MPI_Datatype mpiType = MPITypeInfer<T>::type()
#endif
                              ) -> RaggedHandle<T> {
    static_assert(std::is_trivially_copyable_v<T>, "T needs to be trivially copyable");
    requireEntityCount(DataType::Cell);
    if (counts.size() != m_originalSize[0]) {
      throwError("a ragged array needs one count per cell, but got",
                 counts.size(),
                 "counts for",
                 m_originalSize[0],
                 "cells");
    }

    auto offsets = internal::RaggedBuffer::offsetsOf(counts);
    internal::DataBuffer values(offsets.back(),
                                1,
                                sizeof(T),
                                internal::typeTag<T>()
#ifdef USE_MPI
                                    ,
                                mpiType
#endif // USE_MPI
    );

    const auto existing = m_cellRaggedIndex.find(name);
    const auto index =
        (existing != m_cellRaggedIndex.end()) ? existing->second : m_cellRagged.size();
    if (existing == m_cellRaggedIndex.end()) {
      m_cellRaggedIndex[name] = index;
      m_cellRagged.emplace_back();
    }
    m_cellRagged[index].reset(std::move(offsets), std::move(values));

    return RaggedHandle<T>(index, DataType::Cell, m_identity.get());
  }

  /**
   * Looks up a ragged cell data array by name and checks that it holds T.
   */
  template <typename T>
  [[nodiscard]] auto findRagged(const std::string& name) const -> RaggedHandle<T> {
    const auto it = m_cellRaggedIndex.find(name);
    if (it == m_cellRaggedIndex.end()) {
      throwError("there is no ragged cell data array named", name);
    }
    if (m_cellRagged[it->second].values().typeTag() != internal::typeTag<T>()) {
      throwError("ragged data array",
                 name,
                 "holds values of",
                 m_cellRagged[it->second].values().elemBytes(),
                 "bytes and was asked for as",
                 sizeof(T),
                 "byte values of another type");
    }
    return RaggedHandle<T>(it->second, DataType::Cell, m_identity.get());
  }

  /**
   * The values a ragged handle names.
   */
  template <typename T>
  [[nodiscard]] auto raggedData(const RaggedHandle<T>& handle) -> RaggedView<T> {
    requireOwn(handle.valid(), handle.m_owner);
    auto& array = m_cellRagged[handle.m_index];
    return RaggedView<T>(
        reinterpret_cast<T*>(array.values().data()), array.offsets().data(), array.entities());
  }

  template <typename T>
  [[nodiscard]] auto raggedData(const RaggedHandle<T>& handle) const -> RaggedView<const T> {
    requireOwn(handle.valid(), handle.m_owner);
    const auto& array = m_cellRagged[handle.m_index];
    return RaggedView<const T>(reinterpret_cast<const T*>(array.values().data()),
                               array.offsets().data(),
                               array.entities());
  }

  /**
   * Gives back the handle of this mesh that names the array a handle of another
   * one names. A clone holds the same arrays at the same places, so a caller
   * that cloned a mesh can carry its handles over.
   *
   * The value type is checked, so an array that the two meshes no longer agree
   * on is caught here rather than read as the wrong thing.
   */
  template <typename T>
  [[nodiscard]] auto rebase(const DataHandle<T>& handle) const -> DataHandle<T> {
    if (!handle.valid()) {
      throwError("a data handle was used before it named anything");
    }
    const auto& index = (handle.type() == DataType::Vertex) ? m_vertexDataIndex : m_cellDataIndex;
    const auto count =
        (handle.type() == DataType::Vertex) ? m_vertexData.size() : m_cellData.size();
    static_cast<void>(index);
    if (handle.m_index >= count) {
      throwError("this mesh holds no array where the handle points; it was not cloned from the"
                 " mesh that handed the handle out");
    }
    const auto& buffer = (handle.type() == DataType::Vertex) ? m_vertexData[handle.m_index].original
                                                             : m_cellData[handle.m_index];
    if (buffer.typeTag() != internal::typeTag<T>()) {
      throwError("the array this handle points at holds values of",
                 buffer.elemBytes(),
                 "bytes of another type here");
    }
    return adopt(handle);
  }

  /**
   * Names the array the cells are built from, which generateMesh() uses.
   */
  void setConnectivity(DataHandle<GlobalId> connectivity) { m_connectivity = connectivity; }

  /**
   * Names the array holding the vertex positions.
   */
  void setGeometry(DataHandle<double> geometry) { m_geometry = geometry; }

  [[nodiscard]] auto connectivity() const -> DataHandle<GlobalId> { return m_connectivity; }

  [[nodiscard]] auto geometry() const -> DataHandle<double> { return m_geometry; }

  /**
   * Whether a data array of the given name and kind exists.
   */
  [[nodiscard]] auto has(const std::string& name, DataType type) const -> bool {
    const auto& index = (type == DataType::Vertex) ? m_vertexDataIndex : m_cellDataIndex;
    return index.find(name) != index.end();
  }

  /**
   * Whether the named array exists and holds values of type T.
   */
  template <typename T>
  [[nodiscard]] auto holds(const std::string& name, DataType type) const -> bool {
    const auto& index = (type == DataType::Vertex) ? m_vertexDataIndex : m_cellDataIndex;
    const auto it = index.find(name);
    if (it == index.end()) {
      return false;
    }
    const auto& buffer =
        (type == DataType::Vertex) ? m_vertexData[it->second].original : m_cellData[it->second];
    return buffer.typeTag() == internal::typeTag<T>();
  }

  /**
   * Looks up a data array by name and checks that it holds T.
   *
   * This is the one place where a name, which may come from a parameter file,
   * turns into a handle that needs no cast afterwards.
   */
  template <typename T>
  [[nodiscard]] auto find(const std::string& name, DataType type) const -> DataHandle<T> {
    const auto& index = (type == DataType::Vertex) ? m_vertexDataIndex : m_cellDataIndex;
    const auto it = index.find(name);
    if (it == index.end()) {
      throwError(
          "there is no", (type == DataType::Vertex ? "vertex" : "cell"), "data array named", name);
    }

    const auto& buffer =
        (type == DataType::Vertex) ? m_vertexData[it->second].original : m_cellData[it->second];
    if (buffer.typeTag() != internal::typeTag<T>()) {
      throwError("data array",
                 name,
                 "holds values of",
                 buffer.elemBytes(),
                 "bytes and was asked for as",
                 sizeof(T),
                 "byte values of another type");
    }

    return DataHandle<T>(it->second, type, buffer.elemCount(), m_identity.get());
  }

  /**
   * The values a handle names.
   */
  template <typename T>
  [[nodiscard]] auto data(const DataHandle<T>& handle) -> DataView<T> {
    auto& buffer = bufferOf(handle);
    return DataView<T>(reinterpret_cast<T*>(buffer.data()), buffer.entities(), buffer.elemCount());
  }

  template <typename T>
  [[nodiscard]] auto data(const DataHandle<T>& handle) const -> DataView<const T> {
    const auto& buffer = bufferOf(handle);
    return DataView<const T>(
        reinterpret_cast<const T*>(buffer.data()), buffer.entities(), buffer.elemCount());
  }

  /**
   * The values a vertex handle names, after the vertices have been distributed.
   */
  template <typename T>
  [[nodiscard]] auto distributedData(const DataHandle<T>& handle) const -> DataView<const T> {
    assert(handle.type() == DataType::Vertex);
    requireOwn(true, handle.m_owner);
    const auto& buffer = m_vertexData[handle.m_index].distributed;
    return DataView<const T>(
        reinterpret_cast<const T*>(buffer.data()), buffer.entities(), buffer.elemCount());
  }

#ifdef USE_MPI
  void setComm(MPI_Comm comm) { m_comm = comm; }
#endif // USE_MPI

  /** The name the kind of every cell is filed under */
  static constexpr const char* CellTypeName = "celltype";

  /**
   * Hands over the kind of every cell of a mixed mesh. It is filed as cell
   * data, so it travels with its cell through partitioning and cloning.
   */
  void setCellTypes(const CellType* types) {
    static_assert(Topo == MIXED, "only a mixed mesh needs the kind of its cells");
    m_cellTypes = addDataArray<std::uint8_t>(
        CellTypeName, reinterpret_cast<const std::uint8_t*>(types), DataType::Cell, {});
  }

  /**
   * The kind of every cell of a mixed mesh.
   */
  [[nodiscard]] auto cellTypes() const -> DataView<const std::uint8_t> {
    static_assert(Topo == MIXED, "only a mixed mesh has cells of more than one kind");
    if (!m_cellTypes.valid()) {
      throwError("a mixed mesh needs the kind of every cell; call setCellTypes first");
    }
    return data(m_cellTypes);
  }

  /**
   * Gives the entity distribution for cells or vertices.
   */
  [[nodiscard]] auto distributor(DataType type) const -> const Distributor& {
    requireEntityCount(type);
    return *m_distributor[static_cast<int>(type)];
  }

  /**
   * Spreads the given total number of entities evenly over the ranks, which is
   * the split a reader of one shared file produces.
   */
  void setTotalSize(DataType type, std::size_t total) {
    int rank = 0;
    int procs = 1;
#ifdef USE_MPI
    MPI_Comm_rank(m_comm, &rank);
    MPI_Comm_size(m_comm, &procs);
#endif // USE_MPI

    const auto index = static_cast<int>(type);
    m_distributor[index] = Distributor(total, procs);
    m_originalTotalSize[index] = total;
    m_originalSize[index] = m_distributor[index]->offsetAndSize(rank).second;
  }

  /**
   * Sets the number of entities this rank holds.
   */
  void setSize(DataType type, std::size_t value) {
    const auto index = type == DataType::Vertex ? 1 : 0;
    m_originalSize[index] = value;
    m_distributor[index] = makeDistributor(value);
    m_originalTotalSize[index] = m_distributor[index]->totalSize();
  }

  template <typename T>
  auto addDataArray(const std::string& name,
                    const T* rawData,
                    DataType type,
                    const std::vector<size_t>& sizes
#ifdef USE_MPI
                    ,
                    MPI_Datatype mpiType = MPITypeInfer<T>::type()
#endif
  ) {
    static_assert(std::is_trivially_copyable_v<T>, "T needs to be trivially copyable");
    static_assert(std::is_trivially_default_constructible_v<T>,
                  "T needs to be trivially default constructible");

    size_t elemSize = 1;
    for (auto size : sizes) {
      elemSize *= size;
    }

    // rawData is owned by the caller and holds exactly the entities this rank
    // has been assigned, which need not be an even share of the total.
    const auto handle = allocateData<T>(name,
                                        type,
                                        sizes
#ifdef USE_MPI
                                        ,
                                        mpiType
#endif // USE_MPI
    );
    // A rank without entities has nothing to copy, and neither array needs to
    // exist then; memcpy takes no null pointer, even for no bytes.
    const auto bytes = sizeof(T) * m_originalSize[static_cast<int>(type)] * elemSize;
    if (bytes > 0) {
      std::memcpy(data(handle).data(), rawData, bytes);
    }
    return handle;
  }

  void partition(const int* partition) {
    [[maybe_unused]] int rank = 0;
    int procs = 1;
#ifdef USE_MPI
    MPI_Comm_rank(m_comm, &rank);
    MPI_Comm_size(m_comm, &procs);
#endif // USE_MPI

    {
      // Create sorting indices
      std::vector<Size> indices(m_originalSize[0]);
      std::iota(indices.begin(), indices.end(), 0);

      std::sort(indices.begin(), indices.end(), [&](const auto& i1, const auto& i2) {
        return partition[i1] < partition[i2];
      });

      // Sort cell data
      for (auto& array : m_cellData) {
        auto sorted = array.sameLayout(m_originalSize[0]);
        for (std::size_t i = 0; i < m_originalSize[0]; i++) {
          sorted.copyEntity(i, array, indices[i]);
        }
        array = std::move(sorted);
      }

      // The same for the arrays with a count of their own per cell, where the
      // values of a cell move as a block.
      for (auto& array : m_cellRagged) {
        std::vector<Size> counts(m_originalSize[0]);
        for (std::size_t i = 0; i < m_originalSize[0]; i++) {
          counts[i] = array.count(indices[i]);
        }
        auto offsets = internal::RaggedBuffer::offsetsOf(counts);

        auto sorted = array.values().sameLayout(offsets.back());
        for (std::size_t i = 0; i < m_originalSize[0]; i++) {
          for (Size j = 0; j < counts[i]; ++j) {
            sorted.copyEntity(offsets[i] + j, array.values(), array.offsets()[indices[i]] + j);
          }
        }
        array.reset(std::move(offsets), std::move(sorted));
      }
    }

    // Compute exchange info
    std::vector<Size> sendCounts(procs);
    for (std::size_t i = 0; i < m_originalSize[0]; i++) {
      assert(partition[i] < procs);
      ++sendCounts[partition[i]];
    }

#ifdef USE_MPI
    const auto cells = internal::Exchange::ofSendCounts(std::move(sendCounts), m_comm);
#else  // USE_MPI
    const internal::Exchange cells(sendCounts, sendCounts);
#endif // USE_MPI

    [[maybe_unused]] const auto sentCells = m_originalSize[0];
    m_originalSize[0] = cells.recvTotal();
    m_distributor[0] = makeDistributor(m_originalSize[0]);

#ifdef USE_MPI
    // Exchange cell data
    for (auto& array : m_cellData) {
      auto received = array.sameLayout(m_originalSize[0]);
      cells.alltoallv(array.data(), received.data(), array.mpiType(), m_comm);
      array = std::move(received);
    }

    // A ragged array moves in two steps: how many values each cell carries, and
    // then the values themselves, whose counts per rank follow from the first
    // step rather than from the number of cells.
    for (auto& array : m_cellRagged) {
      std::vector<Size> sentCounts(sentCells);
      for (std::size_t i = 0; i < sentCells; ++i) {
        sentCounts[i] = array.count(i);
      }
      std::vector<Size> counts(m_originalSize[0]);
      cells.alltoallv(sentCounts.data(), counts.data(), MPITypeInfer<Size>::type(), m_comm);

      std::vector<Size> sendValues(procs);
      std::vector<Size> recvValues(procs);
      for (int p = 0; p < procs; ++p) {
        for (Size i = 0; i < cells.sendCount(p); ++i) {
          sendValues[p] += sentCounts[cells.sendOffset(p) + i];
        }
        for (Size i = 0; i < cells.recvCount(p); ++i) {
          recvValues[p] += counts[cells.recvOffset(p) + i];
        }
      }
      const internal::Exchange values(std::move(sendValues), std::move(recvValues));

      auto offsets = internal::RaggedBuffer::offsetsOf(counts);
      auto received = array.values().sameLayout(offsets.back());
      values.alltoallv(array.values().data(), received.data(), array.values().mpiType(), m_comm);
      array.reset(std::move(offsets), std::move(received));
    }
#endif // USE_MPI
  }

  void generateMesh() {
    if (!m_connectivity.valid() || !m_geometry.valid()) {
      throwError("the connectivity and the geometry have to be named before the mesh can be"
                 " generated; call setConnectivity and setGeometry");
    }
    distributeVertices({m_connectivity});
    constructGeometry(m_geometry);
    constructMesh(m_connectivity);
  }

  /**
    Distribute all vertex data (including geometric positions)
    to all cells that need it.
   */
  void distributeVertices(const std::vector<DataHandle<GlobalId>>& indexArrays) {
    int rank = 0;
    int procs = 1;
#ifdef USE_MPI
    MPI_Comm_rank(m_comm, &rank);
    MPI_Comm_size(m_comm, &procs);
#endif // USE_MPI

    const auto& vertexDistributor = distributor(DataType::Vertex);
    const auto vertexCount = vertexDistributor.totalSize();
    const auto firstCell = distributor(DataType::Cell).offsetAndSize(rank).first;

    // Generate a list of vertices we need from other processors. An id beyond
    // the vertices of the mesh names a vertex that no rank holds, so it is
    // raised on all ranks before any of them asks for a vertex, as is a failure
    // such as running out of memory.
    internal::Failure failure;
    std::vector<std::unordered_set<GlobalId>> requiredVertexSets(procs);
    try {
      for (const auto& indexArrayHandle : indexArrays) {
        const auto values = data(indexArrayHandle);
        const auto elemCount = values.elemCount();
        const auto* data = values.data();
        for (std::size_t i = 0; i < m_originalSize[0] && !failure.failed(); i++) {
          const auto* cell = data + (i * elemCount);
          for (std::size_t j = 0; j < elemCount; j++) {
            const auto index = cell[j];
            if (index >= vertexCount) {
              reportVertexBeyond(failure, firstCell + i, cell, elemCount, index, vertexCount);
              break;
            }
            const auto proc = vertexDistributor.rankOfEntity(index);
            assert(proc < procs);

            requiredVertexSets[proc].insert(index);
          }
        }
      }
    } catch (const Error& error) {
      failure.record(error);
    } catch (const std::exception& error) {
      failure.report("collecting the vertices of the cells of a rank failed:", error.what());
    }
    raiseTogether(failure);

    // Generate information for requesting vertices
    std::size_t totalVertices = requiredVertexSets[0].size();
    for (int i = 1; i < procs; i++) {
      totalVertices += requiredVertexSets[i].size();
    }

    std::vector<Size> sendCounts(procs);
    std::vector<GlobalId> requiredVertices(totalVertices);

    {
      std::size_t k = 0;
      for (int i = 0; i < procs; i++) {
        sendCounts[i] = requiredVertexSets[i].size();

        for (const auto& it : requiredVertexSets[i]) {
          assert(k < totalVertices);
          requiredVertices[k] = it;
          ++k;
        }
      }
    }

    // Exchange required vertex information; the answers go back the same way
#ifdef USE_MPI
    const auto requests = internal::Exchange::ofSendCounts(std::move(sendCounts), m_comm);
#else  // USE_MPI
    const internal::Exchange requests(sendCounts, sendCounts);
#endif // USE_MPI
    [[maybe_unused]] const auto replies = requests.reversed();

    const Size totalRecv = requests.recvTotal();

    std::vector<GlobalId> distribVertexIds(totalRecv);
#ifdef USE_MPI
    requests.alltoallv(
        requiredVertices.data(), distribVertexIds.data(), MPITypeInfer<GlobalId>::type(), m_comm);
#else  // USE_MPI
    exchangeLocally(requiredVertices.data(), distribVertexIds.data(), totalRecv * sizeof(GlobalId));
#endif // USE_MPI

    // Send back vertex coordinates (and other data)
    std::vector<internal::DataBuffer> distribData;
    distribData.reserve(m_vertexData.size());
    for (const auto& array : m_vertexData) {
      distribData.push_back(array.original.sameLayout(totalRecv));
    }
    std::vector<std::vector<int>> sharedRanks(m_originalSize[1]);
    {
      std::size_t k = 0;
      for (int i = 0; i < procs; i++) {
        for (Size j = 0; j < requests.recvCount(i); j++) {
          assert(k < totalRecv);
          distribVertexIds[k] = vertexDistributor.globalToLocalId(rank, distribVertexIds[k]);

          assert(distribVertexIds[k] < m_originalSize[1]);

          // Handle other vertex data
          for (std::size_t l = 0; l < m_vertexData.size(); l++) {
            distribData[l].copyEntity(k, m_vertexData[l].original, distribVertexIds[k]);
          }

          // Save all ranks for each vertex
          sharedRanks[distribVertexIds[k]].push_back(i);

          ++k;
        }
      }
    }

    for (auto& array : m_vertexData) {
      array.distributed = array.original.sameLayout(totalVertices);
    }
#ifdef USE_MPI
    for (std::size_t i = 0; i < m_vertexData.size(); i++) {
      replies.alltoallv(distribData[i].data(),
                        m_vertexData[i].distributed.data(),
                        distribData[i].mpiType(),
                        m_comm);
    }
#else  // USE_MPI
    for (std::size_t i = 0; i < m_vertexData.size(); i++) {
      exchangeLocally(distribData[i].data(),
                      m_vertexData[i].distributed.data(),
                      m_vertexData[i].distributed.bytes());
    }
#endif // USE_MPI

    distribData.clear();

    // Send back the number of shared ranks for each vertex
    std::vector<unsigned int> distNsharedRanks(totalRecv);
    std::size_t distTotalSharedRanks = 0;
    for (std::size_t i = 0; i < totalRecv; i++) {
      assert(distribVertexIds[i] < m_originalSize[1]);
      distNsharedRanks[i] = static_cast<unsigned int>(sharedRanks[distribVertexIds[i]].size());
      distTotalSharedRanks += distNsharedRanks[i];
    }

    std::vector<unsigned int> recvNsharedRanks(totalVertices);
#ifdef USE_MPI
    replies.alltoallv(distNsharedRanks.data(), recvNsharedRanks.data(), MPI_UNSIGNED, m_comm);
#else  // USE_MPI
    exchangeLocally(
        distNsharedRanks.data(), recvNsharedRanks.data(), totalVertices * sizeof(unsigned int));
#endif // USE_MPI

    // Setup buffers for exchanging shared ranks
    std::vector<Size> sharedSendCounts(procs);
    std::vector<Size> sharedRecvCounts(procs);

    std::vector<int> distSharedRanks(distTotalSharedRanks);
    {
      std::size_t k = 0;
      std::size_t l = 0;
      for (int i = 0; i < procs; i++) {
        for (Size j = 0; j < requests.recvCount(i); j++) {
          assert(k < totalRecv);
          assert(l + sharedRanks[distribVertexIds[k]].size() <= distTotalSharedRanks);
          memcpy(&distSharedRanks[l],
                 sharedRanks[distribVertexIds[k]].data(),
                 sharedRanks[distribVertexIds[k]].size() * sizeof(int));
          l += sharedRanks[distribVertexIds[k]].size();

          sharedSendCounts[i] += sharedRanks[distribVertexIds[k]].size();

          ++k;
        }
      }
    }

    std::size_t recvTotalSharedRanks = 0;
    {
      std::size_t k = 0;
      for (int i = 0; i < procs; i++) {
        for (Size j = 0; j < requests.sendCount(i); j++) {
          assert(k < totalVertices);
          recvTotalSharedRanks += recvNsharedRanks[k];
          sharedRecvCounts[i] += recvNsharedRanks[k];

          ++k;
        }
      }
    }

    std::vector<int> recvSharedRanks(recvTotalSharedRanks);

#ifdef USE_MPI
    const internal::Exchange sharedRankReplies(std::move(sharedSendCounts),
                                               std::move(sharedRecvCounts));
    sharedRankReplies.alltoallv(distSharedRanks.data(), recvSharedRanks.data(), MPI_INT, m_comm);
#else  // USE_MPI
    exchangeLocally(
        distSharedRanks.data(), recvSharedRanks.data(), recvTotalSharedRanks * sizeof(int));
#endif // USE_MPI

    // Generate the vertex array
    m_vertices.resize(totalVertices);

    {
      std::size_t k = 0;
      for (std::size_t i = 0; i < totalVertices; i++) {
        m_vertices[i].m_gid = requiredVertices[i];
        m_vertices[i].m_sharedRanks.resize(recvNsharedRanks[i] - 1);
        std::size_t l = 0;
        for (unsigned int j = 0; j < recvNsharedRanks[i]; j++) {
          if (recvSharedRanks[k] != rank) {
            m_vertices[i].m_sharedRanks[l] = recvSharedRanks[k];
            ++l;
          }
          ++k;
        }
        std::sort(m_vertices[i].m_sharedRanks.begin(), m_vertices[i].m_sharedRanks.end());
      }
    }

    // Construct the g2l map for the vertices
    m_verticesg2l.clear();
    m_verticesg2l.reserve(m_vertices.size());
    for (const auto& vertex : m_vertices) {
      m_verticesg2l.add(vertex.m_gid);
    }
    assert(m_verticesg2l.size() == m_vertices.size());
  }

  /**
    Given all locally-needed vertex data, set up all geometric information.
    Not needed for purely-topological mesh construction.

    Deprecated.
   */
  void constructGeometry(DataHandle<double> geometry) {
    const auto* data = reinterpret_cast<const overtex_t*>(distributedData(geometry).data());
    for (std::size_t i = 0; i < m_vertices.size(); ++i) {
      std::copy(data[i].begin(), data[i].end(), m_vertices[i].m_coordinate.begin());
    }
  }

  /**
    Given all locally-needed vertex data, construct edge and face topology.
   */
  void constructMesh(DataHandle<GlobalId> connectivity) {
    const auto* originalCells = reinterpret_cast<const ocell_t*>(data(connectivity).data());

    // Create the cell, face and edge list
    m_cells.resize(m_originalSize[0]);
    m_v2f.clear();
    m_faces.clear();
    m_v2e.clear();

    GlobalId cellOffset = m_originalSize[0];
#ifdef USE_MPI
    MPI_Scan(MPI_IN_PLACE, &cellOffset, 1, MPITypeInfer<GlobalId>::type(), MPI_SUM, m_comm);
#endif // USE_MPI
    cellOffset -= m_originalSize[0];

    // Every rank builds its part of the mesh on its own. A defect it finds there,
    // or a failure such as running out of memory, is raised on all ranks together
    // before the exchanges below, in which the other ranks would wait for this one
    // forever.
    internal::Failure failure;
    try {
      // A mesh of two dimensions builds no edges (its faces are the segments), so
      // it leaves this builder untouched, which clang-tidy takes for a variable
      // that could be const.
      // NOLINTNEXTLINE(misc-const-correctness)
      internal::UpwardBuilder edgeUpward;
      internal::UpwardBuilder vertexUpward;

      // Nearly every face has two cells. The number of the edges then follows
      // from Euler's formula, vertices - edges + faces - cells = constant. The
      // tables grow if there are more, as in a mixed mesh, of which this counts
      // all cells as tetrahedra.
      constexpr Size SidesPerCell =
          internal::Topology < Topo == MIXED ? TETRAHEDRON : Topo > ::cellfaces();
      const Size cellCount = m_originalSize[0];
      const Size faceCount = SidesPerCell * cellCount / 2 + cellCount / 16;
      m_v2f.reserve(faceCount);
      m_faces.reserve(faceCount);
      if constexpr (internal::Topology<Topo>::dimension() == 3) {
        const Size edgeCount = m_vertices.size() + faceCount - cellCount;
        m_v2e.reserve(edgeCount);
        edgeUpward.reserve(internal::Topology<Topo>::faceedges() * faceCount);
        vertexUpward.reserve(2 * edgeCount);
      } else {
        vertexUpward.reserve(internal::Topology<Topo>::facevertices() * faceCount);
      }

      // The first cell that has a face knows all the edges of it, and the first
      // one that has an edge both its vertices. The cells that come after it have
      // nothing to add to these relations.

      // A mesh of one kind of cell walks the tables of that kind, known while
      // compiling. A mixed one looks up the kind of every cell; the two paths
      // are written out separately so that the common case keeps its tables.
      if constexpr (Topo == MIXED) {
        const auto types = cellTypes();

        for (std::size_t i = 0; i < m_originalSize[0]; i++) {
          m_cells[i].m_gid = i + cellOffset;

          const auto type = static_cast<CellType>(types[i]);
          if (!internal::isSupported(type)) {
            throwError("cell",
                       m_cells[i].m_gid,
                       "is a",
                       internal::nameOf(type),
                       ", which a mixed mesh cannot be built from yet");
          }
          const auto& shape = internal::shapeOf(type);
          m_cells[i].m_type = type;

          requireDistinctVertices(m_cells[i].m_gid, originalCells[i].data(), shape.vertexCount);
          for (std::size_t j = 0; j < shape.vertexCount; j++) {
            m_cells[i].m_vertices[j] = localVertexOf(m_cells[i].m_gid, originalCells[i][j]);
          }
          for (std::size_t j = shape.vertexCount; j < internal::MaxCellVertices; j++) {
            m_cells[i].m_vertices[j] = InvalidLocalId;
          }

          // Faces. A face of fewer vertices than the widest kind is padded,
          // and the padding sorts to the end of the key.
          const auto facesBefore = m_faces.size();
          std::array<LocalId, internal::MaxCellFaces> faces{};
          for (std::size_t j = 0; j < shape.faceCount; ++j) {
            std::array<LocalId, internal::MaxFaceVertices> v{};
            v.fill(InvalidLocalId);
            for (std::size_t d = 0; d < shape.faceVertexCount[j]; ++d) {
              v[d] = m_cells[i].m_vertices[shape.faceVertices[j][d]];
            }
            faces[j] = addFace(m_v2f.add(v), static_cast<LocalId>(i), shape.faceVertexCount[j]);
          }

          for (std::size_t j = 0; j < shape.edgeCount; ++j) {
            const std::array<LocalId, 2> w{m_cells[i].m_vertices[shape.edgeVertices[j][0]],
                                           m_cells[i].m_vertices[shape.edgeVertices[j][1]]};
            const auto edgesBefore = m_v2e.size();
            const auto edgeIdx = m_v2e.add(w);
            for (const auto side : shape.edgeFaces[j]) {
              if (faces[side] >= facesBefore) {
                edgeUpward.add(edgeIdx, faces[side]);
              }
            }
            if (edgeIdx >= edgesBefore) {
              vertexUpward.add(w[0], edgeIdx);
              vertexUpward.add(w[1], edgeIdx);
            }
          }
        }
      } else {
        using Shape = internal::Topology<Topo>;
        constexpr bool HasEdges = Shape::dimension() == 3;

        // The searches of a group of cells are prepared together, so that their
        // waits for the memory overlap (see LocalIdMap).
        constexpr Size CellsAtOnce = 32;
        using VertexKey = typename decltype(m_verticesg2l)::Prepared;
        using FaceKey = typename decltype(m_v2f)::Key;
        using EdgeKey = typename decltype(m_v2e)::Key;
        std::array<std::array<VertexKey, Shape::cellvertices()>, CellsAtOnce> vertexKeys{};
        std::array<std::array<FaceKey, Shape::cellfaces()>, CellsAtOnce> faceKeys{};
        // A mesh of two dimensions leaves these untouched, too.
        // NOLINTNEXTLINE(misc-const-correctness)
        std::array<std::array<EdgeKey, Shape::celledges()>, CellsAtOnce> edgeKeys{};

        for (Size first = 0; first < cellCount; first += CellsAtOnce) {
          const Size last = std::min(first + CellsAtOnce, cellCount);

          for (Size i = first; i < last; ++i) {
            for (std::size_t j = 0; j < Shape::cellvertices(); ++j) {
              vertexKeys[i - first][j] = m_verticesg2l.prepare(originalCells[i][j]);
            }
          }

          for (Size i = first; i < last; ++i) {
            auto& cell = m_cells[i];
            cell.m_gid = i + cellOffset;
            cell.m_type = internal::cellTypeOf<Topo>();

            requireDistinctVertices(cell.m_gid, originalCells[i].data(), Shape::cellvertices());
            for (std::size_t j = 0; j < Shape::cellvertices(); ++j) {
              cell.m_vertices[j] = localVertexOf(cell.m_gid, vertexKeys[i - first][j]);
            }

            for (std::size_t j = 0; j < Shape::cellfaces(); ++j) {
              const auto& face = internal::Numbering<Topo>::facevertices()[j];
              std::array<LocalId, Shape::facevertices()> v{};
              for (std::size_t d = 0; d < Shape::facevertices(); ++d) {
                v[d] = cell.m_vertices[face[d]];
              }
              faceKeys[i - first][j] = m_v2f.prepare(v);
            }

            if constexpr (HasEdges) {
              for (std::size_t j = 0; j < Shape::celledges(); ++j) {
                const auto& edge = internal::Numbering<Topo>::edgevertices()[j];
                edgeKeys[i - first][j] =
                    m_v2e.prepare({cell.m_vertices[edge[0]], cell.m_vertices[edge[1]]});
              }
            }
          }

          for (Size i = first; i < last; ++i) {
            // Faces
            const auto facesBefore = m_faces.size();
            std::array<LocalId, Shape::cellfaces()> faces{};
            for (std::size_t j = 0; j < Shape::cellfaces(); ++j) {
              const auto& face = faceKeys[i - first][j];
              faces[j] = addFace(m_v2f.add(face), static_cast<LocalId>(i), Shape::facevertices());
              if constexpr (!HasEdges) {
                if (faces[j] >= facesBefore) {
                  for (const auto vertex : face.key) {
                    vertexUpward.add(vertex, faces[j]);
                  }
                }
              }
            }

            // Edges + Vertex upward information
            if constexpr (HasEdges) {
              for (std::size_t j = 0; j < Shape::celledges(); ++j) {
                const auto& edge = edgeKeys[i - first][j];
                const auto edgesBefore = m_v2e.size();
                const auto edgeIdx = m_v2e.add(edge);
                for (const auto side : internal::Numbering<Topo>::edgefaces()[j]) {
                  if (faces[side] >= facesBefore) {
                    edgeUpward.add(edgeIdx, faces[side]);
                  }
                }
                if (edgeIdx >= edgesBefore) {
                  vertexUpward.add(edge.key[0], edgeIdx);
                  vertexUpward.add(edge.key[1], edgeIdx);
                }
              }
            }
          }
        }
      }

      // Create edges
      m_edges.clear();

      if constexpr (internal::Topology<Topo>::dimension() == 3) {
        edgeUpward.finish(m_v2e.size());
        m_edges.resize(m_v2e.size());
        for (LocalId i = 0; i < m_edges.size(); i++) {
          assert(m_edges[i].m_upward.empty());
          m_edges[i].m_upward.assign(edgeUpward.begin(i), edgeUpward.end(i));
        }
        edgeUpward.clear();
      }

      // Set vertex upward information
      vertexUpward.finish(m_vertices.size());
      for (LocalId i = 0; i < m_vertices.size(); i++) {
        m_vertices[i].m_upward.assign(vertexUpward.begin(i), vertexUpward.end(i));
      }
    } catch (const Error& error) {
      failure.record(error);
    } catch (const std::exception& error) {
      failure.report("the construction of the part of the mesh of a rank failed:", error.what());
    }
    raiseTogether(failure);

    if constexpr (internal::Topology<Topo>::dimension() == 3) {
      // Generate shared information and global ids for edges
      generatedSharedAndGID<edge_t, vertex_t, 2>(m_edges, m_vertices);

      // Generate shared information and global ids for faces
      generatedSharedAndGID<face_t, edge_t, internal::Topology<Topo>::faceedges()>(m_faces,
                                                                                   m_edges);
    } else {
      // skip edges
      generatedSharedAndGID<face_t, vertex_t, 2>(m_faces, m_vertices);
    }

    requireTwoCellsPerFace();
  }

  /**
   * @return The total number of all cells within the mesh.
   */
  auto numTotalCells() const -> GlobalId { return m_originalTotalSize[0]; }

  /**
   * @return The number of original cells on this rank
   *
   * @note This value can change when {@link partition()} is called
   */
  auto numOriginalCells() const -> Size { return m_originalSize[0]; }

  /**
   * @return The number of original vertices on this rank
   */
  auto numOriginalVertices() const -> Size { return m_originalSize[1]; }

  /**
   * @return The original cells on this rank
   *
   * @note The pointer gets invalid when {@link partition()} is called
   */
  auto originalCells() const -> const ocell_t* {
    return reinterpret_cast<const ocell_t*>(data(m_connectivity).data());
  }

  /**
   * @return The original vertices on this rank
   */
  auto originalVertices() const -> const overtex_t* {
    return reinterpret_cast<const overtex_t*>(distributedData(m_geometry).data());
  }

  /**
   * @return The cells of the mesh
   */
  auto cells() const -> const std::vector<cell_t>& { return m_cells; }

  /**
   * @return The facets/faces of the mesh (for 2D: edges)
   */
  auto faces() const -> const std::vector<face_t>& { return m_faces; }

  /**
   * @return The edges of the mesh (only relevant for 3D)
   */
  auto edges() const -> const std::vector<edge_t>& { return m_edges; }

  /**
   * @return The vertices of the mesh
   */
  auto vertices() const -> const std::vector<vertex_t>& { return m_vertices; }

  /**
   * @param vertexIds A list of local vertex ids
   * @return The local face id for the given set of vertices, or InvalidLocalId if
   *  the face does not exist
   */
  auto faceByVertices(
      const std::array<LocalId, internal::Topology<Topo>::facevertices()>& vertexIds) const
      -> LocalId {
    return m_v2f.find(vertexIds);
  }

#ifdef USE_MPI
  /**
   * @return The MPI communicator used by this class. (this field only exists, if MPI is enabled)
   */
  auto comm() const -> const MPI_Comm& { return m_comm; }
#endif

  private:
  /**
   * Raises the defect that any rank has found on all ranks of the mesh, and
   * returns if none has. Collective.
   */
  void raiseTogether(const internal::Failure& failure) const {
#ifdef USE_MPI
    failure.raise(m_comm);
#else  // USE_MPI
    failure.raise();
#endif // USE_MPI
  }

  /**
   * Reports a cell that names a vertex id beyond the vertices of the mesh, apart
   * from the check of every id.
   */
  static void reportVertexBeyond(internal::Failure& failure,
                                 GlobalId cell,
                                 const GlobalId* vertices,
                                 std::size_t count,
                                 GlobalId index,
                                 GlobalId vertexCount) {
    failure.report("cell",
                   cell,
                   "names the vertex",
                   index,
                   ", but the mesh has",
                   vertexCount,
                   "vertices, numbered from 0; its vertices are",
                   internal::listOf(vertices, vertices + count),
                   ".",
                   hintOnVertexBeyond(index, vertexCount));
  }

  /**
   * What a vertex id beyond the vertices of the mesh may tell about the way the
   * ids were written, or nothing.
   */
  static auto hintOnVertexBeyond(GlobalId index, GlobalId vertexCount) -> std::string {
    if (index == vertexCount && vertexCount > 0) {
      return "The id is the number of vertices, as it would be if the ids counted from 1.";
    }
    // all bits of a value of one, two, ... or eight bytes set
    unsigned int bits = 0;
    for (auto rest = index; rest != 0; rest >>= 1U) {
      ++bits;
    }
    if (bits > 0 && bits % 8 == 0 && (index & (index + 1)) == 0) {
      return "All bits of the id are set, as a writer may set them for a vertex it does not know.";
    }
    return {};
  }

  /**
   * The local id of a vertex that a cell names. The rank has to hold it, which
   * it does for the vertices of the arrays it passed to distributeVertices.
   */
  auto localVertexOf(GlobalId cell, const internal::LocalIdMap<GlobalId>::Prepared& vertex) const
      -> LocalId {
    const auto local = m_verticesg2l.find(vertex);
    if (local == InvalidLocalId) {
      raiseVertexNotHeld(cell, vertex.key);
    }
    return local;
  }

  auto localVertexOf(GlobalId cell, GlobalId vertex) const -> LocalId {
    return localVertexOf(cell, m_verticesg2l.prepare(vertex));
  }

  /**
   * Raises that a cell names a vertex this rank does not hold. It is kept apart
   * from the lookup, which the construction of the cells makes for every vertex.
   */
  [[noreturn]] static void raiseVertexNotHeld(GlobalId cell, GlobalId vertex) {
    throwError("cell",
               cell,
               "names the vertex",
               vertex,
               ", which this rank does not hold; the array of the cells has to be passed to"
               " distributeVertices before the mesh is constructed from it");
  }

  /**
   * Raises, on all ranks, a face that has more than two cells once the cells of
   * the other ranks that hold it count as well, which no rank sees on its own.
   * A rank holds a face for a cell of its own that has it, so each of those
   * ranks adds a cell at least. Collective.
   */
  void requireTwoCellsPerFace() const {
#ifdef USE_MPI
    int rank = 0;
    MPI_Comm_rank(m_comm, &rank);

    internal::Failure failure;
    for (LocalId i = 0; i < m_faces.size(); ++i) {
      const auto& face = m_faces[i];
      // the cells of this rank alone are no more than two
      if (face.m_sharedRanks.empty()) {
        continue;
      }
      const auto local = std::count_if(face.m_upward.begin(),
                                       face.m_upward.end(),
                                       [](LocalId cell) { return cell != InvalidLocalId; });
      if (static_cast<std::size_t>(local) + face.m_sharedRanks.size() > 2) {
        std::vector<GlobalId> cells;
        for (const auto cell : face.m_upward) {
          if (cell != InvalidLocalId) {
            cells.push_back(m_cells[cell].gid());
          }
        }
        const auto vertices = faceVertexIds(i);
        const auto& ranks = face.m_sharedRanks;
        failure.report("the face with the vertices",
                       internal::listOf(vertices.begin(), vertices.end()),
                       "has more than two cells:",
                       cells.size() == 1 ? "the cell" : "the cells",
                       internal::wordsOf(cells.begin(), cells.end()),
                       "on rank",
                       rank,
                       ", and",
                       ranks.size() == 1 ? "a cell on rank" : "cells on the ranks",
                       internal::wordsOf(ranks.begin(), ranks.end()),
                       ". A conforming mesh has at most two cells per face, so the input holds a"
                       " duplicated cell, or cells that overlap.");
        break;
      }
    }
    raiseTogether(failure);
#endif // USE_MPI
  }

  /**
   * Raises an error if a cell names one of its vertices more than once. Some of
   * its faces and edges would collapse then, and the faces that are left would
   * have the cell several times.
   */
  static void requireDistinctVertices(GlobalId cell, const GlobalId* vertices, std::size_t count) {
    for (std::size_t j = 1; j < count; ++j) {
      for (std::size_t k = 0; k < j; ++k) {
        if (vertices[j] == vertices[k]) {
          raiseRepeatedVertex(cell, vertices, count, vertices[j]);
        }
      }
    }
  }

  /**
   * Raises that a cell names one of its vertices more than once, apart from the
   * check of every cell.
   */
  [[noreturn]] static void raiseRepeatedVertex(GlobalId cell,
                                               const GlobalId* vertices,
                                               std::size_t count,
                                               GlobalId repeated) {
    const bool zeros =
        std::all_of(vertices, vertices + count, [](GlobalId vertex) { return vertex == 0; });
    throwError("cell",
               cell,
               "names the vertex",
               repeated,
               "more than once; its vertices are",
               internal::listOf(vertices, vertices + count),
               ".",
               zeros ? "All of them are 0, which is also how a part of a file reads that was"
                       " never written."
                     : "");
  }

  /**
   * Whether two cells have the same vertices, in whatever order.
   */
  [[nodiscard]] auto sameVertices(LocalId first, LocalId second) const -> bool {
    auto these = m_cells[first].m_vertices;
    auto those = m_cells[second].m_vertices;
    std::sort(these.begin(), these.end());
    std::sort(those.begin(), those.end());
    return these == those;
  }

  /**
   * Why a face has more than the two cells a conforming mesh allows.
   */
  [[nodiscard]] auto causeOfThreeCells(const std::array<LocalId, 3>& cells) const -> std::string {
    for (std::size_t j = 1; j < cells.size(); ++j) {
      for (std::size_t k = 0; k < j; ++k) {
        if (sameVertices(cells[k], cells[j])) {
          std::ostringstream out;
          out << "The cells " << m_cells[cells[k]].gid() << " and " << m_cells[cells[j]].gid()
              << " have the same vertices: the input holds a duplicated cell.";
          return out.str();
        }
      }
    }
    return "A conforming mesh has at most two cells per face, so the input holds a duplicated"
           " cell, or cells that overlap.";
  }

  /**
   * The global ids of the vertices of a face, in the order the first cell that
   * has the face lists them on that side.
   */
  [[nodiscard]] auto faceVertexIds(LocalId face) const -> std::vector<GlobalId> {
    const auto& cell = m_cells[m_faces[face].m_upward[0]];
    const auto shape = shapeOf(cell);
    for (unsigned int side = 0; side < shape.faceCount; ++side) {
      std::array<LocalId, internal::Topology<Topo>::facevertices()> key{};
      key.fill(InvalidLocalId);
      for (unsigned int d = 0; d < shape.faceVertexCount[side]; ++d) {
        key[d] = cell.m_vertices[shape.faceVertices[side][d]];
      }
      if (m_v2f.find(key) == face) {
        std::vector<GlobalId> vertices;
        for (unsigned int d = 0; d < shape.faceVertexCount[side]; ++d) {
          vertices.push_back(m_vertices[key[d]].m_gid);
        }
        return vertices;
      }
    }
    return {};
  }

  /**
   * How the cell is built: the shape of its kind in a mixed mesh, otherwise the
   * one of the mesh.
   */
  static auto shapeOf(const cell_t& cell) -> internal::CellShape {
    if constexpr (Topo == MIXED) {
      return internal::shapeOf(cell.type());
    } else {
      static_cast<void>(cell);
      return internal::makeShape<Topo>();
    }
  }

  /**
   * Add a face but only if it does not exist yet
   *
   * @param lid The local id of the face
   * @param plid The local id of the parent
   * @return The local id of the face
   */
  auto addFace(LocalId lid, LocalId plid, unsigned int vertexCount) -> LocalId {
    if (lid < m_faces.size()) {
      // Update an old face (but make sure that only happens once)

      if (m_faces[lid].m_upward[1] != InvalidLocalId) {
        raiseThirdCell(lid, plid);
      }

      m_faces[lid].m_upward[1] = plid;
      if (m_faces[lid].m_upward[1] < m_faces[lid].m_upward[0]) {
        std::swap(m_faces[lid].m_upward[0], m_faces[lid].m_upward[1]);
      }
    } else {
      // New face
      assert(lid == m_faces.size());

      face_t face;
      face.m_upward[0] = plid;
      face.m_upward[1] = InvalidLocalId;
      face.m_vertexCount = static_cast<std::uint8_t>(vertexCount);
      m_faces.push_back(face);
    }

    return lid;
  }

  /**
   * Raises that a third cell has a face that two cells have already, apart from
   * the construction of the faces.
   */
  [[noreturn]] void raiseThirdCell(LocalId face, LocalId cell) const {
    const std::array<LocalId, 3> cells{m_faces[face].m_upward[0], m_faces[face].m_upward[1], cell};
    const auto vertices = faceVertexIds(face);
    throwError("the face with the vertices",
               internal::listOf(vertices.begin(), vertices.end()),
               "has more than two cells: the cells",
               m_cells[cells[0]].gid(),
               ",",
               m_cells[cells[1]].gid(),
               "and",
               m_cells[cells[2]].gid(),
               "have it.",
               causeOfThreeCells(cells));
  }

  /**
   * Generates the shared information and global ids from the downward elements
   *
   * @param elements The elements for which the data should be generated
   * @param down The downward elements
   * @tparam N The number of downward elements
   */
  template <typename E, typename D, std::size_t N>
  void generatedSharedAndGID(std::vector<E>& elements, const std::vector<D>& down) {
#ifdef USE_MPI
    std::vector<std::array<GlobalId, N>> downward(elements.size());

    MPI_Datatype type = MPI_DATATYPE_NULL;
    MPI_Type_contiguous(N, MPITypeInfer<GlobalId>::type(), &type);
    MPI_Type_commit(&type);

    {
      // Collect all shared ranks for each element and downward gids
      std::vector<std::array<const internal::SmallVector<int, 4>*, N>> allShared(elements.size());
      std::vector<std::size_t> downPos(elements.size());

      {

        for (const auto& downElem : down) {
          for (const auto& upwardElem : downElem.m_upward) {
            assert(downPos[upwardElem] < N);
            allShared[upwardElem][downPos[upwardElem]] = &downElem.m_sharedRanks;
            downward[upwardElem][downPos[upwardElem]] = downElem.m_gid;
            ++downPos[upwardElem];
          }
        }
      }

      // Create the intersection of the shared ranks and update the elements.
      // An element is not bounded by N of the ones below it in every kind of
      // cell -- a triangular face has three edges where a quadrilateral one has
      // four -- so the count recorded above says how many there are.
      for (std::size_t i = 0; i < elements.size(); ++i) {
        assert(downPos[i] >= 2);
        assert(allShared[i][0] != nullptr);
        assert(allShared[i][1] != nullptr);

        std::set_intersection(allShared[i][0]->begin(),
                              allShared[i][0]->end(),
                              allShared[i][1]->begin(),
                              allShared[i][1]->end(),
                              std::back_inserter(elements[i].m_sharedRanks));

        internal::SmallVector<int, 4> buffer;
        const auto count = std::min<std::size_t>(downPos[i], N);
        for (std::size_t j = 2; j + 1 <= count && j < N; ++j) {
          buffer.clear();

          assert(allShared[i][j] != nullptr);
          std::set_intersection(elements[i].m_sharedRanks.begin(),
                                elements[i].m_sharedRanks.end(),
                                allShared[i][j]->begin(),
                                allShared[i][j]->end(),
                                std::back_inserter(buffer));

          elements[i].m_sharedRanks.swap(buffer);
        }

        // The slots that stay unused have to sort behind the real ids.
        for (std::size_t j = count; j < N; ++j) {
          downward[i][j] = std::numeric_limits<GlobalId>::max();
        }
      }
    }

    for (auto& downData : downward) {
      internal::exchangeSort<GlobalId, N>(downData.data());
    }

    // Eliminate false positves
    int rank = 0;
    int procs = 1;
    MPI_Comm_rank(m_comm, &rank);
    MPI_Comm_size(m_comm, &procs);

    std::vector<Size> nShared(procs);
    for (const auto& element : elements) {
      for (const auto& rank : element.m_sharedRanks) {
        ++nShared[rank];
      }
    }

    const auto shared = internal::Exchange::ofSendCounts(std::move(nShared), m_comm);
    const std::size_t totalRecvShared = shared.recvTotal();

    {
      std::vector<std::array<GlobalId, N>> recvShared(totalRecvShared);

      {
        std::vector<std::array<GlobalId, N>> sendShared(shared.sendTotal());

        {
          std::vector<std::size_t> sharedPos(procs);

          for (std::size_t i = 0; i < elements.size(); ++i) {
            for (const int rank : elements[i].m_sharedRanks) {
              assert(sharedPos[rank] < shared.sendCount(rank));
              sendShared[shared.sendOffset(rank) + sharedPos[rank]] = downward[i];
              ++sharedPos[rank];
            }
          }
        }

        shared.alltoallv(sendShared.data(), recvShared.data(), type, m_comm);
      }

      {
        std::vector<std::unordered_set<internal::DownElement<N>, internal::DownElementHash<N>>>
            hashedElements(procs);

        std::size_t k = 0;
        for (int i = 0; i < procs; i++) {
          assert(i != rank || shared.recvCount(i) == 0);
          for (Size j = 0; j < shared.recvCount(i); j++) {
            assert(k < totalRecvShared);
            assert(hashedElements[i].find(recvShared[k]) == hashedElements[i].end());
            hashedElements[i].emplace(recvShared[k]);
            k++;
          }
        }

        for (std::size_t i = 0; i < elements.size(); i++) {
          auto it = elements[i].m_sharedRanks.begin();
          while (it != elements[i].m_sharedRanks.end()) {
            if (hashedElements[*it].find(downward[i]) == hashedElements[*it].end()) {
              it = elements[i].m_sharedRanks.erase(it);
            } else {
              ++it;
            }
          }
        }
      }
    }

    // Count owned elements
    std::size_t owned = 0;
    for (const auto& element : elements) {
      if (element.m_sharedRanks.empty() || element.m_sharedRanks[0] > rank) {
        ++owned;
      }
    }

    // Get global id offset
    GlobalId gidOffset = owned;
    MPI_Scan(MPI_IN_PLACE, &gidOffset, 1, MPITypeInfer<GlobalId>::type(), MPI_SUM, m_comm);
    gidOffset -= owned;

    // Set global ids for owned elements and count the number of elements we need to forward
    std::vector<Size> nSendGid(procs);
    std::vector<Size> nRecvGid(procs);
    for (auto& element : elements) {
      if (element.m_sharedRanks.empty() || element.m_sharedRanks[0] > rank) {
        element.m_gid = gidOffset++;

        for (const auto& rank : element.m_sharedRanks) {
          nSendGid[rank]++;
        }
      } else {
        element.m_gid = std::numeric_limits<GlobalId>::max();

        if (!element.m_sharedRanks.empty()) {
          ++nRecvGid[element.m_sharedRanks[0]];
        }
      }
    }

    // Every rank knows which elements it gets the global id of from which rank
    const internal::Exchange gids(std::move(nSendGid), std::move(nRecvGid));
    const std::size_t totalSendGid = gids.sendTotal();
    const std::size_t totalRecvGid = gids.recvTotal();
    std::unordered_map<internal::DownElement<N>, GlobalId, internal::DownElementHash<N>> dg2g;

    {
      std::vector<GlobalId> recvGid(totalRecvGid);
      std::vector<std::array<GlobalId, N>> recvDGid(totalRecvGid);

      // Collect send data
      {
        std::vector<GlobalId> sendGid(totalSendGid);
        std::vector<std::array<GlobalId, N>> sendDGid(totalSendGid);
        {
          std::vector<std::size_t> sendPos(procs);

          for (std::size_t i = 0; i < elements.size(); i++) {
            if (elements[i].m_sharedRanks.empty() || elements[i].m_sharedRanks[0] > rank) {
              for (const int rank : elements[i].m_sharedRanks) {
                assert(sendPos[rank] < gids.sendCount(rank));

                sendGid[gids.sendOffset(rank) + sendPos[rank]] = elements[i].m_gid;
                sendDGid[gids.sendOffset(rank) + sendPos[rank]] = downward[i];
                ++sendPos[rank];
              }
            }
          }
        }

        gids.alltoallv(sendGid.data(), recvGid.data(), MPITypeInfer<GlobalId>::type(), m_comm);
        gids.alltoallv(sendDGid.data(), recvDGid.data(), type, m_comm);
      }

      // Create a hash map from the received elements
      for (std::size_t i = 0; i < totalRecvGid; i++) {
        dg2g.emplace(recvDGid[i], recvGid[i]);
      }
    }

    // Assign gids
    for (std::size_t i = 0; i < elements.size(); i++) {
      if (!elements[i].m_sharedRanks.empty() && elements[i].m_sharedRanks[0] < rank) {
        assert(elements[i].m_gid == std::numeric_limits<GlobalId>::max());

        const auto it = dg2g.find(downward[i]);
        assert(it != dg2g.end());

        elements[i].m_gid = it->second;
      }
    }
    MPI_Type_free(&type);
#else  // USE_MPI
    static_cast<void>(down);

    // This rank owns every element, so the global ids are the local ones and no
    // element sits on a partition boundary.
    for (std::size_t i = 0; i < elements.size(); ++i) {
      elements[i].m_gid = i;
    }
#endif // USE_MPI
  }

  /**
   * Add an edge if it does not exist yet
   *
   * @param edgeUpward The storage for upward information
   * @param lid The local id of the edge
   * @param plid1 The first parent
   * @param plid2 The second parent
   * @return The local id of the edge
   */
  static auto
      addEdge(std::vector<std::set<LocalId>>& edgeUpward, LocalId lid, LocalId plid1, LocalId plid2)
          -> LocalId {
    if (lid >= edgeUpward.size()) {
      assert(lid == edgeUpward.size());
      edgeUpward.emplace_back();
    }
    edgeUpward[lid].insert(plid1);
    edgeUpward[lid].insert(plid2);

    return lid;
  }

  /**
   * Transfers an exchange buffer for the case that this rank is the only
   * participant in the exchange.
   *
   * @param send The send buffer
   * @param recv The receive buffer
   * @param bytes The number of bytes to transfer
   */
  static void exchangeLocally(const void* send, void* recv, std::size_t bytes) {
    if (bytes > 0) {
      std::memcpy(recv, send, bytes);
    }
  }

  public:
  /**
   * Writes a cell data array of vertex ids to a second array, with the ids of
   * the input mesh replaced by the local vertex ids of this rank.
   *
   * The vertices of the source array have to be part of the distribution, so
   * its name has to have been passed to distributeVertices().
   *
   * @param indexDataName The cell data array holding input vertex ids
   * @param localizedName The name to file the translated array under
   */
  auto localize(DataHandle<GlobalId> source, const std::string& localizedName)
      -> DataHandle<GlobalId> {
    const auto input = data(source);
    const auto elemCount = input.elemCount();

    const auto target = allocateData<GlobalId>(localizedName, DataType::Cell, {elemCount});
    auto* output = data(target).data();

    for (std::size_t i = 0; i < input.size(); ++i) {
      const auto local = m_verticesg2l.find(input[i]);
      if (local == InvalidLocalId) {
        throwError("vertex",
                   input[i],
                   "is not held by this rank; pass the array it comes from to"
                   " distributeVertices");
      }
      output[i] = local;
    }
    return target;
  }

  void identify(DataHandle<GlobalId> connectivityToUpdate, DataHandle<GlobalId> identifiersHandle) {
    const auto identifierValues = distributedData(identifiersHandle);
    const auto* identifiers = identifierValues.data();
    auto* connectivity = reinterpret_cast<ocell_t*>(data(connectivityToUpdate).data());
    for (std::size_t i = 0; i < m_originalSize[0]; ++i) {
      const auto original = connectivity[i];
      const auto& vertices = m_cells[i].m_vertices;
      for (std::size_t j = 0; j < internal::Topology<Topo>::cellvertices(); ++j) {
        auto local = vertices[j];
        // A smaller cell of a mixed mesh is padded with vertices it has, for
        // which it keeps no local id; such a vertex takes the identifier of the
        // vertex of the cell it repeats, and one that repeats none keeps its id.
        for (std::size_t k = 0; local == InvalidLocalId && k < vertices.size(); ++k) {
          if (vertices[k] != InvalidLocalId && original[k] == original[j]) {
            local = vertices[k];
          }
        }
        connectivity[i][j] = local != InvalidLocalId ? identifiers[local] : original[j];
      }
    }
  }
};

/** Convenient typedef for tetrahrdral meshes */
using TETPUML = PUML<TETRAHEDRON>;
using HEXPUML = PUML<HEXAHEDRON>;
using MIXEDPUML = PUML<MIXED>;

} // namespace PUML

#endif // PUML_PUML_H

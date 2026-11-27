// SPDX-FileCopyrightText: 2017-2023 Technical University of Munich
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
 * @author David Schneller <david.schneller@tum.de>
 */

#ifndef PUML_PARTITIONPARMETIS_H
#define PUML_PARTITIONPARMETIS_H

#include "PartitionTarget.h"
#include <vector>
#include "utils/logger.h"
#ifdef USE_MPI
#endif // USE_MPI

#ifndef USE_PARMETIS
#warning ParMETIS is not enabled.
#endif

#include <metis.h>
#include <parmetis.h>

#include <cassert>

#include "PartitionBase.h"
#include "PartitionGraph.h"
#include "Topology.h"

namespace PUML {

enum class ParmetisPartitionMode { Default, Geometric };

template <TopoType Topo>
class PartitionParmetis : public PartitionBase<Topo> {

  public:
  PartitionParmetis(ParmetisPartitionMode mode) : mode(mode) {}
#ifdef USE_MPI
  virtual auto partition(int* partition,
                         const PartitionGraph<Topo>& graph,
                         const PartitionTarget& target,
                         int seed = 1) -> PartitioningResult {
    // ParMETIS keeps the weights of a vertex apart, as constraints of their own
    if (!internal::fitsIndexType<idx_t>(
            graph, false, "ParMETIS", "build METIS and ParMETIS with IDXTYPEWIDTH=64")) {
      return PartitioningResult::ERROR;
    }

    auto comm = graph.comm();
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    // ParMETIS refuses a graph with a rank that holds no vertices ("Poor initial vertex
    // distribution"), and with weights, such a rank leaves it before the others do and lets them
    // wait forever. Every rank knows the distribution, so they all give up here together.
    for (std::size_t i = 0; i < graph.processCount(); ++i) {
      if (graph.vertexDistribution()[i + 1] == graph.vertexDistribution()[i]) {
        logWarning(rank) << "ParMETIS cannot partition a graph in which a rank holds no cells, as"
                         << "rank" << i << "does.";
        return PartitioningResult::ERROR;
      }
    }

    std::vector<idx_t> vtxdist(graph.vertexDistribution().begin(),
                               graph.vertexDistribution().end());
    std::vector<idx_t> xadj(graph.adjDisp().begin(), graph.adjDisp().end());
    std::vector<idx_t> adjncy(graph.adj().begin(), graph.adj().end());
    std::vector<idx_t> vwgt(graph.vertexWeights().begin(), graph.vertexWeights().end());
    std::vector<idx_t> adjwgt(graph.edgeWeights().begin(), graph.edgeWeights().end());
    auto cellCount = graph.localVertexCount();

    idx_t ncon = graph.vertexWeightCount();
    if (ncon == 0) {
      ncon = 1;
    }
    idx_t nparts = target.vertexCount();
    std::vector<real_t> tpwgts(nparts * ncon, static_cast<real_t>(1.) / nparts);
    if (!target.vertexWeightsUniform()) {
      for (idx_t i = 0; i < target.vertexCount(); i++) {
        for (idx_t j = 0; j < ncon; ++j) {
          tpwgts[(i * ncon) + j] = target.vertexWeights()[i];
        }
      }
    }

    idx_t options[3] = {1, 0, seed};
    idx_t numflag = 0;
    idx_t wgtflag = 0;
    if (!vwgt.empty()) {
      wgtflag |= 2;
    }
    if (!adjwgt.empty()) {
      wgtflag |= 1;
    }
    std::vector<real_t> ubvec(ncon, target.imbalance() + 1.0);

    idx_t edgecut = 0;
    std::vector<idx_t> part(cellCount);

    int status = METIS_OK;
    if (mode == ParmetisPartitionMode::Default) {
      status = ParMETIS_V3_PartKway(vtxdist.data(),
                           xadj.data(),
                           adjncy.data(),
                           vwgt.empty() ? nullptr : vwgt.data(),
                           adjwgt.empty() ? nullptr : adjwgt.data(),
                           &wgtflag,
                           &numflag,
                           &ncon,
                           &nparts,
                           tpwgts.data(),
                           ubvec.data(),
                           options,
                           &edgecut,
                           part.data(),
                           &comm);
    } else if (mode == ParmetisPartitionMode::Geometric) {
      idx_t ndims = 3;
      std::vector<real_t> xyz;
      graph.geometricCoordinates(xyz);
      status = ParMETIS_V3_PartGeomKway(vtxdist.data(),
                               xadj.data(),
                               adjncy.data(),
                               vwgt.empty() ? nullptr : vwgt.data(),
                               adjwgt.empty() ? nullptr : adjwgt.data(),
                               &wgtflag,
                               &numflag,
                               &ndims,
                               xyz.data(),
                               &ncon,
                               &nparts,
                               tpwgts.data(),
                               ubvec.data(),
                               options,
                               &edgecut,
                               part.data(),
                               &comm);
    } else {
      logError() << "Unknown partitioning mode for ParMETIS";
      return PartitioningResult::ERROR;
    }
    // ParMETIS reduces the outcome of its checks over the ranks, so they all return alike.
    if (status != METIS_OK) {
      logWarning(rank) << "ParMETIS could not partition the graph.";
      return PartitioningResult::ERROR;
    }

    for (int i = 0; i < cellCount; i++) {
      partition[i] = part[i];
    }

    return PartitioningResult::SUCCESS;
  }
#endif // USE_MPI

  private:
  ParmetisPartitionMode mode;
};

} // namespace PUML

#endif // PUML_PARTITIONPARMETIS_H

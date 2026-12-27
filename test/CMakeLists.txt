# SPDX-FileCopyrightText: 2026 Technical University of Munich
#
# SPDX-License-Identifier: BSD-3-Clause

include(FetchContent)

set(PUML_GOOGLETEST_TAG "v1.15.2" CACHE STRING "GoogleTest revision to build against")

FetchContent_Declare(googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG ${PUML_GOOGLETEST_TAG}
  GIT_SHALLOW TRUE)
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

add_executable(puml-tests
  PumlTestMain.cpp
  TestDistributor.cpp
  TestLocalIdMap.cpp
  TestTopology.cpp
  TestMesh.cpp
  TestPartition.cpp
  TestPartitioner.cpp
  TestFaceIterator.cpp
  TestReader.cpp
  TestClone.cpp
  TestError.cpp
  TestDefect.cpp
  TestExchange.cpp
  TestRagged.cpp
  TestMixedReader.cpp
  TestHandle.cpp
  TestLocalize.cpp
  TestSmallVector.cpp)

target_link_libraries(puml-tests PRIVATE PUML::Hdf5 GTest::gtest)
target_compile_definitions(puml-tests
  PRIVATE PUML_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data")

# The sample mesh under a path with a colon in it. On Windows, the drive of the
# absolute path brings one along (and a file name cannot hold another one).
if(WIN32)
  set(PUML_TEST_COLON_MESH "${CMAKE_CURRENT_SOURCE_DIR}/data/mesh.h5")
else()
  set(PUML_TEST_COLON_MESH "${CMAKE_CURRENT_BINARY_DIR}/data:linked/mesh.h5")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/data:linked")
  file(CREATE_LINK "${CMAKE_CURRENT_SOURCE_DIR}/data/mesh.h5" "${PUML_TEST_COLON_MESH}"
       SYMBOLIC COPY_ON_ERROR)
endif()
target_compile_definitions(puml-tests PRIVATE PUML_TEST_COLON_MESH="${PUML_TEST_COLON_MESH}")

# -Wconversion catches the narrowing between the id and size types. Its
# sign-conversion half is left off: MPI counts ranks in int while the
# containers index in size_t, so it fires on every rank loop without pointing
# at a defect. Clang counts it into -Wconversion, hence the explicit switch.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(puml-tests PRIVATE -Wall -Wextra -Wconversion -Wno-sign-conversion -Werror)
endif()

# Built, but not run: they take their input on the command line. The example
# talks to MPI directly; the benchmark runs on a single process without it.
if(PUML_USE_MPI)
  add_executable(puml-example-simple simple-test/puml.cpp)
  target_link_libraries(puml-example-simple PRIVATE PUML::Hdf5)
endif()

add_executable(puml-partition-benchmark PartitionBenchmark.cpp)
target_link_libraries(puml-partition-benchmark PRIVATE PUML::Hdf5)
target_include_directories(puml-partition-benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})

# An entity keeps the ranks it is shared with in a list that holds four of
# them inline, so six ranks are needed for an entity with more than four other
# ranks to share it and the list to grow.
if(PUML_USE_MPI)
  foreach(ranks IN ITEMS 1 2 3 4 6)
    add_test(NAME puml-tests-${ranks}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:puml-tests> ${MPIEXEC_POSTFLAGS})
    list(APPEND puml_test_names puml-tests-${ranks})
  endforeach()
else()
  add_test(NAME puml-tests COMMAND puml-tests)
  list(APPEND puml_test_names puml-tests)
endif()

# A suite that is through in seconds and has not finished after this long is
# waiting for a rank that will not come: it fails rather than hangs.
set(PUML_TEST_TIMEOUT 300 CACHE STRING "Seconds after which a run of the test suite counts as hung")
set_tests_properties(${puml_test_names} PROPERTIES TIMEOUT ${PUML_TEST_TIMEOUT})

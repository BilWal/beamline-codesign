cmake_minimum_required(VERSION 3.16)
project(enigma_g4 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3")

find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})

add_executable(enigma_g4 enigma_g4.cc)
target_link_libraries(enigma_g4 PRIVATE ${Geant4_LIBRARIES})

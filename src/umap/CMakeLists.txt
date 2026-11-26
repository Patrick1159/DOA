cmake_minimum_required(VERSION 3.0.2)
project(umap)

# Add C++11 support
add_compile_options(-std=c++11)

## Find catkin macros and libraries
find_package(catkin REQUIRED COMPONENTS
    roscpp
    std_msgs
    nav_msgs
    geometry_msgs
    message_generation
    cv_bridge
    image_transport
    sensor_msgs
    tf2
    tf2_ros
    tf2_sensor_msgs
    pcl_conversions
    pcl_ros

)

find_package(PCL REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(ZLIB REQUIRED)  # K6 gzip logs

# Add message files
add_message_files(
  FILES
  BoundingBoxes2D.msg
  BoundingBoxes3D.msg
  Segments_list.msg
  SegmentedImage.msg
  MultiImageFeatures.msg
  Obstacles.msg
  TrackerDetail.msg
  TrackerDetailArray.msg
  RematchStatistics.msg
  TrackFeedback.msg
  TrackFeedbackArray.msg
)

# Generate messages
generate_messages(
  DEPENDENCIES
  std_msgs
  sensor_msgs
  geometry_msgs # for history_pos msg
  nav_msgs
)

# Declare catkin package
catkin_package(
   INCLUDE_DIRS include
   LIBRARIES umap
   CATKIN_DEPENDS roscpp message_runtime cv_bridge image_transport sensor_msgs std_msgs nav_msgs pcl_conversions pcl_ros tf2 tf2_ros tf2_sensor_msgs
   DEPENDS EIGEN3 OpenCV
)

###########
## Build ##
###########

## Specify additional locations of header files
include_directories(
    include
    ${catkin_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    ${ZLIB_INCLUDE_DIRS}
)

## Declare a C++ library
add_library(${PROJECT_NAME}
    include/umap/KalmanFilter.cpp
    include/umap/ObstacleTracker.cpp
    include/umap/umapProcess.cpp
    include/umap/umap_bbox_extraction.cpp
    include/umap/umap_visualization.cpp
)

target_link_libraries(${PROJECT_NAME}
    ${catkin_LIBRARIES}
    ${OpenCV_LIBRARIES}
)

## Make sure the library is built before the executables
add_dependencies(${PROJECT_NAME} ${${PROJECT_NAME}_EXPORTED_TARGETS} ${catkin_EXPORTED_TARGETS})

# add_executable(tracker_demo 
#     src/tracker_demo.cpp
# )

# add_executable(getParams 
#     src/params.cpp)
# target_link_libraries(getParams 
#     ${PROJECT_NAME}
#     ${catkin_LIBRARIES})

# coarse match
add_executable(coarse_match
    src/clean_coarse_match.cpp
    src/coarse_matcher.cpp
    src/coarse_match_visualization.cpp
)

add_executable(umap_extract
    src/clean_umap.cpp
)

# add_executable(static_transform_node
#     src/static_tf.cpp
# )

# detailed match
add_executable(detailed_match
    src/clean_detailed_match.cpp
    src/detailed_matcher.cpp
    src/detailed_match_visualization.cpp
)

# target_link_libraries(static_transform_node
#   ${catkin_LIBRARIES}
# )

# final frame convertion
add_executable(bbox_frame_converter src/convert_bbox_frame.cpp)
target_link_libraries(bbox_frame_converter ${catkin_LIBRARIES})
# Link against our library
target_link_libraries(umap_extract
    ${PROJECT_NAME}
    ${catkin_LIBRARIES}
    ${OpenCV_LIBRARIES}
)

target_link_libraries(coarse_match
    ${PROJECT_NAME}
    ${catkin_LIBRARIES}
    ${OpenCV_LIBRARIES}
    ${ZLIB_LIBRARIES}
)

target_link_libraries(detailed_match
    ${PROJECT_NAME}
    ${catkin_LIBRARIES}
    ${OpenCV_LIBRARIES}
    ${ZLIB_LIBRARIES}
)

# Install targets
install(TARGETS ${PROJECT_NAME} umap_extract coarse_match # static_transform_node rematch
    ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Install headers
install(DIRECTORY include/${PROJECT_NAME}/
    DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION}
    FILES_MATCHING PATTERN "*.h"
)

# Unit test of the Kalman tracker (Q(dt), predict paths, per-measurement R)
if(CATKIN_ENABLE_TESTING)
  catkin_add_gtest(kf_test test/kf_test.cpp)
  if(TARGET kf_test)
    target_link_libraries(kf_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the legacy switches (work package V)
  catkin_add_gtest(legacy_test test/legacy_test.cpp)
  if(TARGET legacy_test)
    target_link_libraries(legacy_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the round-5 outlier gate and M-of-N confirmation
  catkin_add_gtest(outlier_test test/outlier_test.cpp)
  if(TARGET outlier_test)
    target_link_libraries(outlier_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the velocity measurement update (switch 1, legacy/velmeas)
  catkin_add_gtest(velmeas_test test/velmeas_test.cpp)
  if(TARGET velmeas_test)
    target_link_libraries(velmeas_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the velocity significance test (switch B, legacy/dyntest)
  catkin_add_gtest(dyntest_test test/dyntest_test.cpp)
  if(TARGET dyntest_test)
    target_link_libraries(dyntest_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the coarse-stage latch of switch B v2 (legacy/dyntest stage coarse)
  catkin_add_gtest(coarse_latch_test test/coarse_latch_test.cpp)
  if(TARGET coarse_latch_test)
    target_link_libraries(coarse_latch_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the horizontal box merge switch of umap_extract (legacy/merge)
  catkin_add_gtest(merge_test test/merge_test.cpp)
  if(TARGET merge_test)
    target_link_libraries(merge_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the U-depth threshold switch of umap_extract (legacy/udepth_thresh, item C)
  catkin_add_gtest(udepth_thresh_test test/udepth_thresh_test.cpp)
  if(TARGET udepth_thresh_test)
    target_link_libraries(udepth_thresh_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the stage-2 M-of-N confirmation of the coarse latch (dyntest/confirm_m, confirm_n)
  catkin_add_gtest(coarse_confirm_test test/coarse_confirm_test.cpp)
  if(TARGET coarse_confirm_test)
    target_link_libraries(coarse_confirm_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the id association of the segmentation-first front end (tracker_node/EXTERNAL_IDS)
  catkin_add_gtest(external_ids_test test/external_ids_test.cpp)
  if(TARGET external_ids_test)
    target_link_libraries(external_ids_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the 2-D box alignment of the coarse node (regression of the coarse_match SIGSEGV of 2026-11-25)
  catkin_add_gtest(box2d_align_test test/box2d_align_test.cpp)
  if(TARGET box2d_align_test)
    target_link_libraries(box2d_align_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
  # Unit test of the pure logic of the re-match interface (rematch/enable): lost-track pools, reach gate, thresholded assignment, EMA feature, link map
  catkin_add_gtest(rematch_test test/rematch_test.cpp)
  if(TARGET rematch_test)
    target_link_libraries(rematch_test ${PROJECT_NAME} ${catkin_LIBRARIES})
  endif()
endif()

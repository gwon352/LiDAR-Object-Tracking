cmake_minimum_required(VERSION 3.0.2)
project(lidar_pkg)
find_package(catkin REQUIRED COMPONENTS
  geometry_msgs
  message_generation
  nav_msgs
  rospy
  sensor_msgs
  std_msgs
  visualization_msgs
)
add_message_files(
  FILES
  Cluster.msg
  ClusterArray.msg
)
generate_messages(
  DEPENDENCIES
  geometry_msgs
  std_msgs
)
catkin_package(
  CATKIN_DEPENDS geometry_msgs message_runtime nav_msgs rospy sensor_msgs std_msgs visualization_msgs
)
include_directories(
  ${catkin_INCLUDE_DIRS}
)
catkin_install_python(PROGRAMS scripts/lidar_clustering.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(FILES tracking.py pointcloud.py DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

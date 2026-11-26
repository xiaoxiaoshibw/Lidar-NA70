from glob import glob
from setuptools import find_packages, setup


package_name = "na70_wire_tracker"


setup(
    name=package_name,
    version="0.2.0",
    packages=find_packages(exclude=("test",)),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/config", glob("config/*.yaml")),
        (f"share/{package_name}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy", "scipy"],
    tests_require=["pytest"],
    zip_safe=True,
    maintainer="ly",
    maintainer_email="ly@todo.todo",
    description="ROS2 Humble wrapper for the unified prior-free causal NA70 thin-wire tracker (na70_core.wire).",
    license="MIT",
    entry_points={
        "console_scripts": [
            "wire_tracker_node = na70_wire_tracker.wire_tracker_node:main",
            "pcap_ros2_replayer = na70_wire_tracker.pcap_ros2_replayer:main",
        ],
    },
)

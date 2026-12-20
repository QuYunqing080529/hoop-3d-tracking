import os
from glob import glob

from setuptools import find_packages, setup

package_name = "hoop_localizer"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages",
         ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"),
         glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"),
         glob("config/*")),
        *[(os.path.join("share", package_name, "datasets", seg),
           glob(f"datasets/{seg}/*")) for seg in ["A", "B", "C", "S"]],
        (os.path.join("share", package_name, "datasets", "reference"),
         ["datasets/reference/confidence_model.json"]),
        (os.path.join("share", package_name, "datasets", "reference", "keyframes"),
         glob("datasets/reference/keyframes/*")),
        (os.path.join("share", package_name, "datasets", "reference", "features"),
         glob("datasets/reference/features/*")),
        (os.path.join("share", package_name, "datasets", "reference", "global"),
         glob("datasets/reference/global/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="E1G+OPT3 hoop localizer ROS 2 replay/online node",
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "localizer = hoop_localizer.localizer:main",
            "online_localizer = hoop_localizer.online_localizer:main",
        ],
    },
)

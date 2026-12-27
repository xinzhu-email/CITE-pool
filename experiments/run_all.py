"""Reproduce all four sections or select one dataset with --case."""
from _shared import reproduce
from section1.run import train as panel_benchmark
from section2.run import train as joint_training
from section3.run import train as clinical_cohort
from section4.run import train as spatial_transfer


if __name__ == "__main__":
    reproduce({
        "section1": panel_benchmark,
        "section2": joint_training,
        "section3": clinical_cohort,
        "section4": spatial_transfer,
    })

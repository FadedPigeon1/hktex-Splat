"""Command-line entry point for HKS surface training.

Forwards to splatting_script.experiments.train_surface; nothing runs on the
GPU until --execute. Original HKTex stays in hktex.
Main API: main.
"""
def main(argv=None):
    from splatting_script.experiments.train_surface import main as run
    return run(argv)

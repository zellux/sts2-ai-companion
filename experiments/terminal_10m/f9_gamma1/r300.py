"""Reproduce the F10 R300 blog comparison from local Benchmark V1 runs."""
import json

from paired import compare, load


if __name__ == "__main__":
    parent, p = load("eval36_r800")
    previous, b = load("eval_gamma1_r1000")
    latest, c = load("eval_gamma1_r1100")
    print(json.dumps(dict(F9_R800=p, F10_R200=b, F10_R300=c,
                          fixed_A_parent_to_R300=compare(parent, latest),
                          fixed_A_R200_to_R300=compare(previous, latest)), indent=2))

"""Compare the F10 R400 checkpoint to its two preceding milestones."""
import json

from paired import compare, load


if __name__ == "__main__":
    early, a = load("eval_gamma1_r1000")
    previous, b = load("eval_gamma1_r1100")
    latest, c = load("eval_gamma1_r1200")
    print(json.dumps(dict(F10_R200=a, F10_R300=b, F10_R400=c,
                          fixed_A_R200_to_R300=compare(early, previous),
                          fixed_A_R300_to_R400=compare(previous, latest),
                          fixed_A_R200_to_R400=compare(early, latest)), indent=2))

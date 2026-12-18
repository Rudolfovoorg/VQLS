"""
Finite-shot VQLS optimization using CMA-ES.

Reuses the validated VQLS problem, original ansatz,
and Hadamard-test cost implementation.
"""

import argparse
import time
from pathlib import Path

import cma
import numpy as np

from vqls_core import (
    VQLSProblem,
    load_problem,
    initial_theta,
)

from vqls_hadamard import HadamardCost


def main():

    ap = argparse.ArgumentParser(
        description="Finite-shot CMA-ES VQLS"
    )

    ap.add_argument("--data", required=True)
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--population", type=int, default=10)
    ap.add_argument("--maxiter", type=int, default=300)
    ap.add_argument("--shots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--run-id", default="run")
    ap.add_argument("--with-imag", action="store_true")

    args = ap.parse_args()

    if args.population < 2:
        ap.error("Population must be at least 2")

    if args.maxiter < args.population:
        ap.error("Budget must be >= population")

    if args.maxiter % args.population:
        ap.error("Budget must be divisible by population")

    if args.shots < 1:
        ap.error("Shots must be positive")

    if not np.isfinite(args.sigma) or args.sigma <= 0:
        ap.error("Sigma must be finite and positive")

    # Load the generic linear system.
    A, b, meta = load_problem(args.data)

    # Automatic layer selection.
    prob = VQLSProblem(A, b, meta=meta)

    theta0 = initial_theta(prob.n_params, args.seed)

    generations = args.maxiter // args.population

    print("=" * 64)
    print("CMA-ES FINITE-SHOT VQLS")
    print("=" * 64)

    print(f"Dataset       : {args.data}")
    print(f"System qubits : {prob.n}")
    print("Ancilla       : 1")
    print(f"Ansatz        : {prob.ansatz}")
    print(f"Layers        : {prob.layers}")
    print(f"Parameters    : {prob.n_params}")
    print(f"Sigma         : {args.sigma}")
    print(f"Population    : {args.population}")
    print(f"Generations   : {generations}")
    print(f"Evaluations   : {args.maxiter}")
    print(f"Shots/circuit : {args.shots}")
    print(f"Seed          : {args.seed}")
    print(f"CMA version   : {cma.__version__}")

    # Reuse the validated Hadamard-test implementation.
    t_build = time.time()

    cost = HadamardCost(
        prob,
        with_imag=args.with_imag,
    )

    print(
        f"Built {cost.n_circuits:,} circuits "
        f"in {time.time() - t_build:.1f} s"
    )

    print(
        f"Shots per evaluation: "
        f"{cost.n_circuits * args.shots:,}"
    )

    # Independent random generator for measurement seeds.
    rng = np.random.default_rng(args.seed)

    # Initialize CMA-ES.
    es = cma.CMAEvolutionStrategy(
        theta0,
        args.sigma,
        {
            "popsize": args.population,
            "seed": args.seed,
            "verbose": -9,
            "verb_log": 0,
            "maxfevals": args.maxiter,
        },
    )

    Path("results").mkdir(exist_ok=True)

    csv_path = Path("results") / (
        f"hadamard_{meta['name']}_CMAES_"
        f"{args.shots}shots_sigma{args.sigma}_"
        f"{args.run_id}.csv"
    )

    best_cost = np.inf
    best_theta = theta0.copy()
    best_eval = 0

    count = 0
    invalid_count = 0

    t0 = time.time()

    with open(csv_path, "w") as f:

        f.write(
            "eval,generation,C_L_measured,"
            "psi_norm,seconds,"
            + ",".join(
                f"theta_{i}"
                for i in range(prob.n_params)
            )
            + "\n"
        )

        for generation in range(generations):

            candidates = es.ask()
            values = []

            for theta in candidates:

                theta = np.asarray(theta, dtype=float)

                t1 = time.time()

                # Only finite-shot measurements are used
                # by the optimizer.
                res = cost.evaluate(
                    theta,
                    args.shots,
                    seed=int(rng.integers(1 << 30)),
                )

                dt = time.time() - t1

                cl = float(res["CL"])

                count += 1

                if not res["valid"]:
                    invalid_count += 1
                    print(
                        f"WARNING eval {count}: "
                        "invalid measured normalization",
                        flush=True,
                    )

                values.append(cl)

                if res["valid"] and cl < best_cost:

                    best_cost = cl
                    best_theta = theta.copy()
                    best_eval = count

                f.write(
                    f"{count},{generation + 1},"
                    f"{cl:.12e},"
                    f"{res['psi_norm']:.12e},"
                    f"{dt:.2f},"
                    + ",".join(
                        f"{t:.10f}" for t in theta
                    )
                    + "\n"
                )

                f.flush()

                print(
                    f"  eval {count:5d} "
                    f"measured C_L = {cl:.6f} "
                    f"best = {best_cost:.6f} "
                    f"({dt:.1f} s)",
                    flush=True,
                )

            # Update CMA-ES using measured costs only.
            es.tell(candidates, values)

            print(
                f"generation {generation + 1:3d} "
                f"| eval {count:4d} "
                f"| generation best = {min(values):.6e} "
                f"| overall best = {best_cost:.6e} "
                f"| sigma = {es.sigma:.6f}",
                flush=True,
            )

    elapsed = time.time() - t0

    assert count == args.maxiter

    if best_eval == 0:
        raise RuntimeError(
            "No valid measured candidate was found"
        )

    print("\noptimizer   : CMA-ES")
    print("message     : Evaluation budget completed")
    print(f"evaluations : {count} ({elapsed:.1f} s)")

    print(
        f"returned    : Lowest MEASURED cost candidate "
        f"({best_cost:.6e} at evaluation {best_eval})"
    )

    print(f"invalid evals: {invalid_count}")
    print(f"history     : {csv_path}")

    print(
        f"resources   : "
        f"{count * cost.n_circuits:,} circuits, "
        f"{count * cost.n_circuits * args.shots:,} shots"
    )

    theta_path = csv_path.with_suffix(".npy")
    np.save(theta_path, best_theta)

    print(f"parameters  : {theta_path}")

    # Exact diagnostics are performed only after optimization.
    prob.report(best_theta)


if __name__ == "__main__":
    main()

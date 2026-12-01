#!/usr/bin/env python3
"""n-qubit GHZ sampler using Bloqade's Gemini Cirq noise pipeline.

Converts a SQUIN GHZ circuit to Cirq, applies the selected Gemini one- or
two-zone noise model, loads the noisy circuit back into SQUIN, and samples it.
Because Gemini Cirq models do not currently inject atom loss, --atom_loss is
implemented as one explicit SQUIN qubit_loss checkpoint before measurement.
"""

import argparse
from typing import Any

from bloqade import squin
from bloqade.cirq_utils import emit_circuit, noise, load_circuit
from bloqade.types import MeasurementResult
from dump_noiseModel import (
    dump_noise_parameters,
    noise_model_name,
    select_noise_model,
    set_loss_parameters,
)
from kirin.dialects import ilist
from Util_Squin import (
    get_lost_measurement_result,
    print_counts,
    print_loss_summary,
    run_kernel_shots,
    split_erasure_counts,
)
from view_cirq_circ import ViewNoisyCirqCirc

# The splitter adds ">>" and a one-character longer continuation label.
PRINT_LINE_LEN = 128


def generate_ghz_program(default_num_qubits: int = 2):
    @squin.kernel
    def ghz_prog(n: int) -> ilist.IList[MeasurementResult, Any]:
        q = squin.qalloc(n)
        squin.h(q[0])
        for i in range(n - 1):
            squin.cx(q[i], q[i + 1])
        return squin.broadcast.measure(q)
    return ghz_prog, default_num_qubits

def apply_gemini_noise(kernel_prog: Any, num_qubits: int, zone_type: int, atom_loss: float, verb: int):
    """Transpilation pipeline as shown in your heuristic noisy simulation slide."""
    # 1. Setup the hardware-specific noise model.
    # Bloqade's Gemini Cirq models currently do not inject atom loss, so
    # atom_loss is also applied explicitly as a SQUIN qubit_loss channel below.
    noise_model = select_noise_model(zone_type)
    if atom_loss > 0.0:
        noise_model = set_loss_parameters(noise_model, atom_loss)
    if verb > 1:
        print(f"\n{noise_model_name(zone_type)} parameters:")
        dump_noise_parameters(noise_model)
    
    # 2. Export Squin kernel to Cirq
    cirq_ideal = emit_circuit(kernel_prog, args=(num_qubits,), ignore_returns=True) #
    if verb > 0:
        print("\nIdeal Cirq circuit before noise:")
        print(cirq_ideal)
    
    # 3. Add noise using QuEra's Gemini model
    cirq_noisy = noise.transform_circuit(cirq_ideal, model=noise_model) #
    
    # 4. Cirq back to a Squin kernel. With return_register=True this returns
    # qubits, so wrap it in a measured SQUIN program before sampling shots.
    noisy_prep = load_circuit(cirq_noisy, return_register=True, kernel_name="ghz_gemini_prep") #

    @squin.kernel
    def noisy_ghz_prog(atom_loss: float) -> ilist.IList[MeasurementResult, Any]:
        q = noisy_prep()
        squin.broadcast.qubit_loss(atom_loss, q)
        return squin.broadcast.measure(q)

    return noisy_ghz_prog, (atom_loss,)

def main() -> None:
    ghz_prog, default_num_qubits = generate_ghz_program()

    parser = argparse.ArgumentParser()
    prs = parser.add_argument
    prs("--shots", type=int, default=1000)
    prs("-q", "--qubits", type=int, default=default_num_qubits, help="number of qubits")
    prs("-v", "--verb", type=int, default=1, help="verbosity")
    prs("--zone_type", type=int, choices=(1, 2), default=1, help="Gemini zone architecture: 1 or 2")
    prs("--atom_loss", type=float, default=0.05, help="if nonzero, set all loss parameters to this value")
    args = parser.parse_args()
    for arg in vars(args):  print( 'myArg:',arg, getattr(args, arg))

    if args.qubits < 1:
        raise ValueError("number of qubits must be at least 1")

    # Define and transpile the circuit with noise
    noisy_prog, noisy_args = apply_gemini_noise(
        ghz_prog, args.qubits, args.zone_type, args.atom_loss, args.verb
    )
    if args.verb > 1:
        noisy_prog.print()
    elif args.verb == 1:
        viewer = ViewNoisyCirqCirc(str(emit_circuit(noisy_prog, args=noisy_args, ignore_returns=True)))
        print(viewer.gate_aliases() + '\n')
        print(viewer.emit_circ(PRINT_LINE_LEN - 3, 2))

    # Run the noisy simulation
    lost_result = get_lost_measurement_result()
    if args.atom_loss > 0:
        if lost_result is None:
            print("erasure readout: this PyQrack install does not expose a Lost result")
        else:
            print("erasure readout: lost atoms are reported as e")
    counts = run_kernel_shots(
        noisy_prog, noisy_args, args.shots, loss_m_result=lost_result
    )
    
    print(f"Noisy {args.qubits}-qubit GHZ results ({noise_model_name(args.zone_type)}, {args.shots} shots)")
    counts_no_erasure, counts_with_erasure = split_erasure_counts(counts)
    shots_no_erasure = sum(counts_no_erasure.values())
    shots_with_erasure = sum(counts_with_erasure.values())
    print_loss_summary(counts)
    print(f"shots requested: {args.shots}")
    print(f"shots without erasure: {shots_no_erasure}")
    print(f"shots with erasure: {shots_with_erasure}")
    print(f"\nCounts without erasure {shots_no_erasure}:")
    print_counts(counts_no_erasure)
    print(f"\nCounts with erasure {shots_with_erasure}:")
    print_counts(counts_with_erasure)

if __name__ == "__main__":
    main()

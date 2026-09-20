from pathlib import Path

from bloqade import squin
from bloqade.gemini import logical, GeminiLogicalSimulator

# A decorated function is required to define a Bloqade kernel.
@logical.kernel(aggressive_unroll=True, verify=True)
def main():
    reg = squin.qalloc(1)
    squin.u3(theta=0.0, phi=0.0, lam=0.0, qubit=reg[0])
    return logical.default_post_processing(reg)


task = GeminiLogicalSimulator().task(main)
circuit = task.tsim_circuit
diagram = circuit.diagram(height=circuit.num_qubits * 15)
svg_path = Path("1_logical_noisy_gemini.svg")
svg_path.write_text(diagram._svg, encoding="utf-8")
print(f"Saved SVG: {svg_path}")

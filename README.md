# lqg-positive-matter-assembler

Research code for configuring "positive" matter distributions (stress-energy with T_μν ≥ 0) in a Bobrick-Martire-type geometry, with a metric-tensor and curvature model, a matter-assembly model, energy-condition monitoring, and safety-system simulations. It also includes integration code for the enhanced simulation framework.

**Status: simulation prototype. Nothing has been built or measured.** The code checks energy conditions in the model's own equations. It does not show that a physical distribution of this kind can be made, and the T_μν ≥ 0 constraint is an input assumption, not a result. Earlier text in this README described precision, digital-twin fidelity and "production" readiness; those figures are not supported here and have been removed. The safety modules are software models and are not certified.

## Layout

| Area | Location | Notes |
|---|---|---|
| Geometry | `src/core/bobrick_martire_geometry.py` | `BobrickMartireGeometryController`, shape optimiser, metric-tensor and curvature classes |
| Matter assembly | `src/core/matter_assembler.py`, `src/core/lqg_integration.py` | Assembler model and LQG terms |
| Stress-energy control | `src/control/stress_energy_controller.py` | Control of the stress-energy model |
| Energy conditions and safety | `src/control/energy_condition_monitor.py`, `src/control/safety_systems.py` | Monitoring and safety simulations |
| Integration | `src/integration/lqg_enhanced_simulation_integration.py`, `src/dynamic_backreaction_integration.py` | Links to the simulation framework |
| Config | `config.yaml` | Parameters used by the examples |
| Examples | `examples/basic_assembly_demo.py`, `examples/integrated_simulation_demo.py` | Demonstration scripts |
| Tests | `test_framework.py` | Test script |
| Docs | `docs/` | Technical notes; some are historical status reports |

## Setup

```bash
pip install -r requirements.txt
```

The requirements file includes large optional packages. The examples need `numpy`, `scipy` and `sympy`.

## Running

```bash
python examples/basic_assembly_demo.py
python examples/integrated_simulation_demo.py
python test_framework.py
```

## Limitations

- The distribution and geometry parameters are assumptions set in `config.yaml` and the geometry classes. Results change with them.
- Energy-condition checks are only as good as the stress-energy model they are applied to.
- The safety and monitoring modules are simulated. They are not connected to any instrument.
- The demo images in `demo_output/` are generated plots from the author's runs. Re-run the demos before relying on them.

## Licence

See [LICENSE](LICENSE).

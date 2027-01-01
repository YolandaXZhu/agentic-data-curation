# Community results

Settings contributed by others through pull requests. Each one was re-evaluated by us on the same held-out scenes
before it was added. These results are not part of the paper.

Held-out success (%) on 200 held-out scenes; privileged code on 500 held-out scenes. The re-evaluated column is
the final code data policy, evaluated from the released checkpoint.

| Setting | Policy | Contributor | Privileged code | Benchmark data | Initial code data | Final code data | Re-evaluated |
|---|---|---|---:|---:|---:|---:|---:|
| [MimicGen Threading D1](../privileged_code/mimicgen_threading_bctransformer/CHANGES.md) | BC-Transformer | [@Andzy324](https://github.com/Andzy324) ([#2](https://github.com/YolandaXZhu/agentic-data-curation/pull/2)) | 99.4 | 41.5 | 29.5 | 90.5 | 91.0 |
| [ABC-Sim Sweep Away Paper Scraps from Table](../privileged_code/abc_sim_sweep_dit/CHANGES.md) | ABC-DiT | [@adityadutt09](https://github.com/adityadutt09) ([#4](https://github.com/YolandaXZhu/agentic-data-curation/pull/4)) | 48.5 | 47.0 | 18.0 | 66.0 | 66.0 |

Run settings that differ from the released runs:

- **MimicGen Threading D1:** initial code written at effort `high`; agent turns 1 to 5 at effort `medium`; time
  budget 10 h instead of 4 h.

To contribute a setting, see [CONTRIBUTING](../.github/CONTRIBUTING.md).

# Contributing

We welcome new tasks, new benchmarks and better policies. Contributions come in as pull requests to this
repository; demonstrations and checkpoints stay on your own Hugging Face repository and are linked from the pull
request.

## What to contribute

- **A new task** on a supported benchmark.
- **A new benchmark**, with its simulator adapter in [`sim_adapters/`](../sim_adapters) and its environment, collection
  and evaluation in [`benchmarks/`](../benchmarks).
- **A better policy** for an existing setting.

To suggest a task without code, open an issue with the **Task request** form.

## Steps

1. **Fork** this repository and create a branch.
2. **Add the setting** in the same layout as the existing ones:
   - an entry in [`scripts/settings.py`](../scripts/settings.py) (setting ID `<benchmark>_<task>_<policy>`);
   - the initial and final privileged code in `privileged_code/<setting>/initial` and `.../final`, with a short
     `CHANGES.md` describing what changed and why;
   - the training recipe in [`policies/recipes/`](../policies/recipes) (the benchmark's official recipe for the policy, plus your final
     choices);
   - the held-out scenes in `evaluation/heldout_scenes/<setting>.npz` (see [`evaluation/heldout_scenes/README.md`](../evaluation/heldout_scenes/README.md)).
3. **Check** that everything loads and validates:
   ```bash
   python -m pytest tests
   python tests/check_programs.py
   ```
4. **Evaluate** the final policy on the held-out scenes:
   ```bash
   python scripts/eval.py --setting <setting> --run <run dir> --split heldout --out heldout.json
   ```
5. **Upload** the demonstrations and checkpoints to your Hugging Face repository.
6. **Open a pull request** with the code, `heldout.json` and the Hugging Face links.

## Rules for results

- The held-out scenes are fixed before any improvement and are used only for the reported number. Use development
  scenes (`--split dev`) for everything else.
- Report the held-out success rate with its `heldout.json`.
- Keep the benchmark's policy architecture and training algorithm; change the privileged code, the data and the
  training recipe.
- Name data and checkpoints `initial_code` and `final_code`, as in the released settings.

Accepted settings are re-evaluated on the held-out scenes and added to
[community results](../docs/community_results.md).

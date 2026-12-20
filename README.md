<div align="center">

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo/adc-lockup-dark.svg"><img src="docs/assets/logo/adc-lockup-light.svg" alt="Agentic Data Curation" width="520"></picture>

<h3>Coding Agents Can Train Policies to Privileged-Code Success Rates</h3>

<a href="https://yolandaxzhu.com/">Yolanda X. Zhu</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://ehehee.github.io/">Shuangyu Xie</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://keplerc.github.io/">Kaiyuan Chen</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://uksangyoo.github.io/">Uksang Yoo</a><sup>1</sup> &nbsp;·&nbsp;
<a href="https://yukezhu.me/">Yuke Zhu</a><sup>2</sup> <br>
<a href="https://jimfan.me/">Linxi "Jim" Fan</a><sup>2</sup> &nbsp;·&nbsp;
<a href="https://blogs.nvidia.com/blog/author/spencerhuang/">Spencer Huang</a><sup>2</sup> &nbsp;·&nbsp;
<a href="https://goldberg.berkeley.edu/">Ken Goldberg</a><sup>1</sup>

<sup>1</sup>UC Berkeley &nbsp;&nbsp;&nbsp; <sup>2</sup>NVIDIA

<br>

<a href="https://yolandaxzhu.com/agentic-data-curation/"><img src="docs/assets/buttons/project.svg" alt="Project page" height="40"></a>
<a href="https://arxiv.org/abs/2612.06252"><img src="docs/assets/buttons/paper.svg" alt="Paper (PDF)" height="40"></a>
<a href="https://huggingface.co/xinyue-zhu/agentic-data-curation"><img src="docs/assets/buttons/checkpoints.svg" alt="Checkpoints on Hugging Face" height="40"></a>
<a href="https://huggingface.co/datasets/xinyue-zhu/agentic-data-curation-demos"><img src="docs/assets/buttons/demonstrations.svg" alt="Demonstrations on Hugging Face" height="40"></a>
<a href="LICENSE"><img src="docs/assets/buttons/license.svg" alt="MIT License" height="40"></a>

</div>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="docs/assets/media/distribution-dark.webp"><img src="docs/assets/media/distribution-light.webp" alt="Demonstration trajectories: the initial data distribution (tangled orange lines with an ambiguous strategy, large motion, uneven speed, pauses and no error recovery) becomes the data after Data Curation (a tight green bundle with a consistent strategy, smooth motion, no pauses and error recovery)" width="520"></picture></p>

**Agentic Data Curation** is a novel, fully autonomous Agentic Robotics paradigm. Coding agents write privileged code that generates demonstrations, train policies, analyze their failures and refine the code, the data and the training to maximize policy success. Across 11 single tasks, average policy success reaches **98.0%** with Agentic Data Curation, nearly matching the privileged code (99.1%), compared with **39.7%** with the benchmarks' published data and training recipes on the nine tasks that provide them. On the 15 tasks of two multi-task suites, it rises from **63.5%** to **94.7%**. Policies trained in simulation digital twins transfer **zero-shot to the real robot**.

---
### 📰 News
- **[2026/12/14]** Code, prompts and harness for five new tasks on humanoids, dexterous hands and mobile manipulators are now available! See the [**new tasks**](docs/new_tasks.md).
- **[2026/12/02]** 🔥 Initial release of code, checkpoints and demonstrations! Get started [**here**](#-try-it).

## 🧩 Tasks

<p align="center"><img src="docs/assets/buttons/growing.svg" alt="Still growing, updated December 14, 2026" height="32"></p>

Agentic Data Curation has been tested on **30 tasks** from **12 benchmarks**.

<p align="center"><img src="docs/assets/media/task-wall.webp" alt="Policies trained with Agentic Data Curation on 30 tasks from 12 benchmarks" width="100%"></p>

## 🚀 Try it

**1. Evaluate a policy trained with Agentic Data Curation**

```bash
git clone https://github.com/YolandaXZhu/agentic-data-curation.git && cd agentic-data-curation
bash try.sh
```

Runs a released *MimicGen Coffee* policy, prints its success rate and saves videos to `try_out/`.

**2. Run Agentic Data Curation yourself**

```bash
bash examples/mimicgen_coffee/run.sh
```

A coding agent improves the policy on its own (needs [Claude Code](https://docs.anthropic.com/en/docs/claude-code); see the [starter example](examples/mimicgen_coffee)).

**3. Or hand it to your coding agent**

Open [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (or any coding agent) in this repository and ask:
```
Set up this repository and run Agentic Data Curation on MimicGen Coffee.
```
The agent follows [`AGENTS.md`](AGENTS.md): it installs what's needed, checks the installation, starts the run and reports progress.

Needs Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/).

## 🧭 Explore more

- [Install other benchmarks](docs/install.md)
- [Evaluate or reproduce any released policy](docs/reproduction.md)
- [Write initial privileged code for a new task](sim_adapters/README.md)
- [Agent guide](agent/README.md)
- [Released checkpoints and demonstrations](scripts/release/README.md)

## 🧠 How Agentic Data Curation works

<p align="center"><img src="docs/assets/method-loop.png" alt="Agentic Data Curation: (a) the teacher-student performance gap on robomimic Square (privileged code succeeds, the policy trained on its data fails), (b) the loop in which the coding agent writes privileged code, collects demos and trains the policy, evaluates and analyzes failures, and refines code, data and training, (c) data refinement from the initial to the final code data, (d) average policy success with published benchmark data, initial code data and after Agentic Data Curation" width="100%"></p>

**Agentic Data Curation** takes as input a robot task with a fixed policy architecture and training algorithm, and outputs privileged code, demonstrations and a trained policy.

- **Privileged code.** A coding agent writes privileged code, a [graph-as-policy (GaP)](https://graph-robots.github.io/gap/)
  program that reads simulator state and solves the task ([`privileged_code/`](privileged_code)).
- **Data and training.** The agent collects demonstrations from the code, with optional noise injection and state disturbances,
  selects data and trains the policy with the benchmark's official recipe ([`policies/`](policies), [`policies/recipes/`](policies/recipes)).
- **Failure analysis.** The agent evaluates the policy on development scenes, records rollout videos and analyzes where
  the policy fails ([`agent/`](agent)).
- **Refinement.** The agent refines the code, the data and the training, and repeats. The
  final policy is evaluated on held-out scenes ([`evaluation/heldout_scenes/`](evaluation/heldout_scenes), [`evaluation/results/`](evaluation/results)).

## 🤝 Contributing

We welcome new tasks, benchmarks and better policies. Fork this repository, add your task, benchmark or policy, evaluate it on the held-out scenes and open a pull request. Demonstrations and checkpoints stay on your own
Hugging Face repository, linked from the pull request. See [CONTRIBUTING.md](.github/CONTRIBUTING.md), or open a
**Task request** issue to suggest what to cover next. Accepted contributions are re-evaluated and listed in
[community results](docs/community_results.md).

## 🙏 Acknowledgements

Agentic Data Curation is built on [Graph-as-Policy](https://github.com/graph-robots/graph-as-policy),
[robomimic](https://github.com/ARISE-Initiative/robomimic),
[MimicGen](https://github.com/NVlabs/mimicgen),
[RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin),
[SimScale](https://github.com/ARISE-Initiative/simscale),
[ALOHA](https://github.com/tonyzhaozh/act),
[VABAR](https://github.com/BerkeleyAutomation/VABAR),
[ManiSkill3](https://github.com/haosulab/ManiSkill),
[RoboSimStudio](https://github.com/robosimstudio/robosimstudio),
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
[DexMimicGen](https://github.com/NVlabs/dexmimicgen),
[Gymnasium-Robotics](https://github.com/Farama-Foundation/Gymnasium-Robotics) (Adroit),
[RoboCasa](https://github.com/robocasa/robocasa),
[RoboCasa GR-1 Tabletop Tasks](https://github.com/robocasa/robocasa-gr1-tabletop-tasks),
[LeRobot](https://github.com/huggingface/lerobot) and
[openpi](https://github.com/Physical-Intelligence/openpi).
Thanks to their authors.

## 📝 Citation

```bibtex
@article{agenticdatacuration2026,
  title  = {Agentic Data Curation: Coding Agents Can Train Policies to Privileged-Code Success Rates},
  author = {Zhu, Yolanda X. and Xie, Shuangyu and Chen, Kaiyuan and Yoo, Uksang and
            Zhu, Yuke and Fan, Linxi and Huang, Spencer and Goldberg, Ken},
  url    = {https://arxiv.org/abs/2612.06252},
  year   = {2026}
}
```

Privileged code is written as GaP programs, so please also cite GaP
([paper](https://arxiv.org/abs/2607.05369), entry in [CITATION.cff](.github/CITATION.cff)).

## 📄 License

Agentic Data Curation is released under the [MIT License](LICENSE). The benchmarks, simulators, assets and policy
implementations it builds on keep their own licenses.

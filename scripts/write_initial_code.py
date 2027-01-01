#!/usr/bin/env python3
"""Write initial privileged code (a GaP program) for a setting with a coding agent (step 1 of the paper).

    python scripts/write_initial_code.py --setting ID --out WORKSPACE [--task-index K] [--profile hybrid|vision|privileged]
                                   [--prompt clean|legacy] [--briefing-seeds 64] [--model MODEL] [--max-turns N]
                                   [--build-only] [--dry-run]

Builds an isolated agent workspace for the setting's task (sim_adapters.workspace: the authoring prompt
sim_adapters/prompts/graph.md filled with the task, what the program observes under the chosen profile, the rules,
how to build and check the graph, and pointers to the workspace's reference files -- the measured simulator briefing,
the tool contract tools.md, the skill catalog -- plus the helper scripts rollout_dev.sh / validate.sh /
show_graph.sh), then runs the coding agent in it with the Claude Code CLI (`claude -p`, the prompt in WORKSPACE/prompt.md). The agent writes
WORKSPACE/workflow/ (workflow.json + scripts/) and checks it on development scenes with ./rollout_dev.sh; the
program is accepted when it succeeds on at least 97% of the held-out scenes (./rollout_final.sh, run once).

Copy the accepted WORKSPACE/workflow/ to privileged_code/<setting>/initial/workflow/ to start the improvement loop
(scripts/improve.py) from it.

--prompt legacy uses sim_adapters/prompts/graph_legacy.md instead, the prompt the released initial privileged code was
written with (the task JSON, observation schema and briefing inline). Under every prompt and profile the program is
checked against the profile's tool rule; hybrid and privileged programs read the simulator state through the
read-only sim.* tools.

--build-only writes the workspace and stops (run the agent yourself); --dry-run prints what would run and writes
nothing. Building the workspace needs the setting's simulator (the briefing measures it; --briefing-seeds 0 skips
the measurement). VABAR and RoboSimStudio programs are authored in RoboSimStudio's own GaP harness, not here.
"""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# setting -> (task file under sim_adapters/tasks/, the profile its initial code is written under);
# "{k}" = --task-index for multi-task settings
TASKS = {
    "robomimic_square_bcrnn": ("robomimic/square.json", "vision"),
    "mimicgen_three_piece_assembly_bctransformer": ("mimicgen/mg1_three_piece_assembly_d1.json", "privileged"),
    "mimicgen_kitchen_dp": ("mimicgen/mg1_kitchen_d1.json", "vision"),
    "mimicgen_coffee_act": ("mimicgen/mg1_coffee_d1.json", "vision"),
    "mimicgen_threading_bctransformer": ("mimicgen/mg1_threading_d1.json", "privileged"),
    "robotwin_pick_dual_bottles_dp": ("robotwin/pick_dual_bottles.json", "vision"),
    "robotwin_5task_pi05": ("robotwin/{k}.json", "vision"),
    "aloha_insertion_act": ("aloha/act_insertion.json", "vision"),
    "maniskill_lift_peg_upright_act": ("maniskill/lift_peg_upright.json", "vision"),
    "yamlab_put_pot_on_cooktop_dp": ("yamlab/put_pot_on_cooktop.json", "vision"),
    "libero_long_smolvla": ("libero/libero10_t{k}.json", "vision"),
    "dexmimicgen_pouring_act": ("dexmimicgen/pouring.json", "hybrid"),
    "dexmimicgen_drawer_cleanup_act": ("dexmimicgen/drawer_cleanup.json", "hybrid"),
    "adroit_door_act": ("adroit/door.json", "hybrid"),
    "robocasa_pnp_counter_to_sink_act": ("robocasa/pnp_counter_to_sink.json", "hybrid"),
    "robocasa_potato_microwave_act": ("robocasa/potato_microwave.json", "hybrid"),
    "abc_sim_sweep_dit": ("abc_sim/sweep_away_paper_scraps_from_table.json", "hybrid"),
}
ROBOTWIN_5 = ("click_bell", "turn_switch", "move_can_pot", "pick_dual_bottles", "blocks_ranking_size")
ELSEWHERE = {"vabar_scissor_hanging_act", "robosimstudio_insert_plate_act", "robosimstudio_tape_in_drawer_act"}


def task_file(setting: str, index: str | None) -> str:
    name, _ = TASKS[setting]
    if "{k}" not in name:
        return name
    if index is None:
        choices = ", ".join(ROBOTWIN_5) if setting == "robotwin_5task_pi05" else "0..9"
        raise SystemExit(f"{setting} is multi-task: give --task-index ({choices})")
    if setting == "robotwin_5task_pi05" and index not in ROBOTWIN_5:
        raise SystemExit(f"--task-index for {setting}: one of {', '.join(ROBOTWIN_5)}")
    return name.format(k=index)


def agent_command(ws: Path, model: str, max_turns: int) -> list[str]:
    claude = os.environ.get("CLAUDE_BIN", "claude")
    return [claude, "-p", f"Read {ws / 'prompt.md'} and do the task it describes. Work only inside {ws}.",
            "--model", model, "--max-turns", str(max_turns), "--output-format", "stream-json", "--verbose",
            "--permission-mode", "bypassPermissions"]   # the workspace deny rules still apply


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True, choices=sorted(set(TASKS) | ELSEWHERE))
    p.add_argument("--out", required=True, type=Path, help="workspace folder (must not exist)")
    p.add_argument("--task-index", help="multi-task settings: LIBERO-Long task 0..9 or the RoboTwin task name")
    p.add_argument("--profile", choices=("hybrid", "vision", "privileged"), default="hybrid",
                   help="what the program may observe (default hybrid = RGB-D cameras, proprioception and the "
                        "read-only sim.* tools; vision = RGB-D cameras and proprioception only)")
    p.add_argument("--prompt", choices=("clean", "legacy"), default="clean",
                   help="the graph prompt (default clean; legacy = the prompt the released initial privileged code "
                        "was written with)")
    p.add_argument("--briefing-seeds", type=int, default=64, help="reset samples for the measured briefing (0: none)")
    p.add_argument("--model", default=os.environ.get("MODEL", "claude-opus-5-5"))
    p.add_argument("--max-turns", type=int, default=400)
    p.add_argument("--build-only", action="store_true", help="write the workspace, do not start the agent")
    p.add_argument("--dry-run", action="store_true", help="print what would run; write nothing")
    a = p.parse_args()
    if a.setting in ELSEWHERE:
        raise SystemExit(f"{a.setting}: its privileged code is authored in RoboSimStudio's GaP harness "
                         "(see benchmarks/vabar/README.md); this script covers the other settings")
    task = task_file(a.setting, a.task_index)
    profile = a.profile
    ws = a.out.resolve()
    build = (f"sim_adapters.workspace.build_workspace({task!r}, {str(ws)!r}, mode='graph', profile={profile!r}, "
             f"prompt_style={a.prompt!r}, briefing_seeds={a.briefing_seeds}); sim_adapters.isolation.write_settings({str(ws)!r})")
    cmd = agent_command(ws, a.model, a.max_turns)
    print(f"+ build workspace: {build}")
    if not a.build_only:
        print(f"+ (cd {shlex.quote(str(ws))} && {shlex.join(cmd)} > {shlex.quote(str(ws / 'agent.jsonl'))})")
    if a.dry_run:
        return 0
    if ws.exists():
        raise SystemExit(f"{ws} exists: choose a new --out")
    from sim_adapters import isolation
    from sim_adapters.spec import task_path
    from sim_adapters.workspace import build_workspace
    build_workspace(task_path(task), ws, mode="graph", profile=profile, briefing_seeds=a.briefing_seeds,
                    isolate=False, prompt_style=a.prompt)
    print(f"wrote workspace {ws} (isolation rules: {isolation.write_settings(ws)})")
    if a.build_only:
        return 0
    if shutil.which(cmd[0]) is None:
        raise SystemExit(f"{cmd[0]} not found: install the Claude Code CLI or set CLAUDE_BIN")
    with open(ws / "agent.jsonl", "w") as log:
        code = subprocess.call(cmd, cwd=ws, stdout=log, stderr=subprocess.STDOUT)
    print(f"agent finished (exit {code}); the program is {ws / 'workflow'}; transcript {ws / 'agent.jsonl'}")
    return code


if __name__ == "__main__":
    sys.exit(main())

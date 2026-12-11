from experiment_utils import RunSpec, curriculum_stages


def test_run_id_is_stable():
    spec = RunSpec("sac", "shaped", True, 2, 1000)
    assert spec.run_id == "sac__shaped__curriculum__seed-2"


def test_curriculum_step_budget_is_preserved():
    stages = curriculum_stages(401, True)
    assert len(stages) == 3
    assert sum(stage[2] for stage in stages) == 401
    assert stages[0][0] < stages[-1][0]
    assert stages[0][1] > stages[-1][1]


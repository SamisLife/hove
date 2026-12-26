from bench.episode import run


def test_an_episode_does_not_depend_on_what_ran_before_it():
    keys = ("water_deg", "beads", "blocks", "ok")
    first = run("stop only", "garbage", seed=1)
    run("no gate", "jump", seed=1)
    again = run("stop only", "garbage", seed=1)
    assert [first[k] for k in keys] == [again[k] for k in keys]


def test_every_episode_starts_with_a_full_cup():
    from bench.episode import _lifted
    for seed in range(4):
        assert not _lifted(seed)[0].spilled().any()

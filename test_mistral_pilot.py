import json

import pytest

import mistral_pilot as pilot


def examples():
    return [
        (
            tier,
            kind,
            {
                "id": f"{tier}-{kind}-{i}",
                "labels": ["0", "1"] if kind == "score" else ["no", "yes"],
                "question": {
                    "type": kind,
                    "criteria": ["bad", "good"]
                    if kind == "score"
                    else {"no": "false", "yes": "true", "false": "no", "true": "yes"},
                    "instructions": "pick",
                },
                "state": "message",
            },
            "1" if kind == "score" else "yes",
        )
        for tier in pilot.TIERS
        for kind in ("choice", "noul", "score")
        for i in range(6)
    ]


def test_balanced_and_outcome_independent():
    data = examples()
    chosen = pilot.select(data)
    assert len(chosen) == 13 and len({i for i, _ in chosen}) == 13
    assert [r[0] for _, r in chosen[1:]] == list(pilot.TIERS) * 4
    assert [i for i, _ in chosen] == [
        i for i, _ in pilot.select([(t, k, x, "no") for t, k, x, _ in data])
    ]
    with pytest.raises(ValueError):
        pilot.select([])


def test_no_gold_in_prompts():
    entry = {
        "id": "secret",
        "state": {"x": "hello\nworld"},
        "labels": ["0", "1"],
        "question": {
            "type": "score",
            "instructions": "rate",
            "criteria": ["bad", "good"],
        },
    }
    q = pilot.prompt(entry)
    assert "secret" not in q and "\n" not in q
    assert json.loads(q)["options"] == {"A": "bad", "B": "good"}
    entry = {
        **entry,
        "labels": ["no", "yes"],
        "question": {
            "type": "noul",
            "criteria": {"true": "Y", "false": "N"},
            "instructions": "?",
        },
    }
    assert json.loads(pilot.prompt(entry))["options"] == {"A": "N", "B": "Y"}


def test_strict_reduction():
    data = pilot.select(examples())
    line = "1 110 50.5 4096 -0.7 -0.1"
    rows = pilot.reduce_run(data, [line] * 13)
    assert len(rows) == 12 and all(r["correct"] for r in rows)
    assert all("state" not in r for r in rows)
    for bad in (
        line[:4],
        line.replace("50.5", "nan"),
        line.replace("-0.1", "-inf"),
        line.replace("1 110", "0 110"),
        line.replace("4096", "-1"),
    ):
        with pytest.raises(ValueError):
            pilot.reduce_run(data, [bad] * 13)
    with pytest.raises(ValueError):
        pilot.reduce_run(data, [line] * 12)


def test_prepare_and_grade_protocol(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(pilot, "verify_inputs", lambda _: None)
    monkeypatch.setattr(pilot, "dataset", lambda _: examples())
    pilot.main(None)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 13
    for line in lines:
        n, prompt = line.split("\t")
        assert int(n) == len(json.loads(prompt)["options"])
    results = tmp_path / "pilot.raw"
    results.write_text("0 62 100 0 -0.01 -9.4\n" * 13)
    pilot.main(results)
    reports = json.loads(capsys.readouterr().out)
    assert len(reports) == 12 and sum(r["correct"] for r in reports) == 0

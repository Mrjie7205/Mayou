from tools.summarize_calibration import build_report


def test_since_filters_compact_sample_timestamps(tmp_path):
    run_dir = tmp_path / "run"
    decisions_dir = tmp_path / "decisions"
    run_dir.mkdir()
    decisions_dir.mkdir()
    (run_dir / "summary.jsonl").write_text(
        "\n".join(
            [
                '{"ts":"20260714-040559","device":"V1-4","screen":"in_game","hand_count":1,"hand_avg_confidence":0.1}',
                '{"ts":"20260714-040600","device":"V1-5","screen":"in_game","hand_count":1,"hand_avg_confidence":0.9}',
            ]
        ),
        encoding="utf-8",
    )

    report = build_report(
        run_dir,
        decisions_dir,
        since="2026-07-14 04:06:00",
    )

    assert report["samples"]["total"] == 1
    assert report["samples"]["by_device"] == {"V1-5": 1}
    assert report["hand_recognition"]["average_confidence"] == 0.9


def test_revealed_table_hands_do_not_pollute_hand_confidence(tmp_path):
    run_dir = tmp_path / "run"
    decisions_dir = tmp_path / "decisions"
    run_dir.mkdir()
    decisions_dir.mkdir()
    (run_dir / "summary.jsonl").write_text(
        "\n".join(
            [
                '{"ts":"20260714-050000","device":"V1-4","screen":"in_game","hand_count":12,"hand_avg_confidence":0.9}',
                '{"ts":"20260714-050001","device":"V1-7","screen":"in_game","hand_count":38,"hand_avg_confidence":0.2}',
                '{"ts":"20260714-050002","device":"V1-6","screen":"in_game","hand_count":8,"actions":["submit_selected"],"hand_avg_confidence":0.3}',
            ]
        ),
        encoding="utf-8",
    )

    report = build_report(run_dir, decisions_dir)

    assert report["samples"]["in_game_with_hand"] == 1
    assert report["samples"]["implausible_hand_count_frames"] == 1
    assert report["samples"]["reveal_like_frames"] == 1
    assert report["hand_recognition"]["average_confidence"] == 0.9

import kaggle_launch


def test_push_kernel_uses_expected_kaggle_cli(tmp_path, monkeypatch):
    calls = []

    def fake_run(cmd, cwd=None, check=False):
        calls.append((cmd, cwd, check))

    monkeypatch.setattr(kaggle_launch.subprocess, "run", fake_run)
    kaggle_launch.push_kernel(tmp_path)

    assert len(calls) == 1
    cmd, cwd, check = calls[0]
    assert cmd[:4] == ["kaggle", "kernels", "push", "-p"]
    assert cmd[4] == str(tmp_path)
    assert check is True
    assert cwd == str(kaggle_launch.os.path.dirname(kaggle_launch.os.path.abspath(kaggle_launch.__file__)))

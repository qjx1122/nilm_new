"""Local-only tests for UTF-8 logging; no models or training involved."""
from pathlib import Path
import subprocess
import sys

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_utf8_logged.py'


def test_utf8_streams_exit_code_and_append(tmp_path):
    log = tmp_path / 'logs' / 'run.log'
    child = "import sys;print('扫描 中文');print('警告 对齐',file=sys.stderr);sys.exit(7)"
    result = subprocess.run([sys.executable, str(SCRIPT), '--log', str(log), '--',
                             sys.executable, '-c', child], capture_output=True,
                            text=True, encoding='utf-8')
    assert result.returncode == 7
    assert '扫描 中文' in result.stdout
    assert '警告 对齐' in result.stdout
    text = log.read_text(encoding='utf-8')
    assert '扫描 中文' in text and '警告 对齐' in text
    assert 'exit code: 7' in text
    again = subprocess.run([sys.executable, str(SCRIPT), '--log', str(log), '--',
                            sys.executable, '-c', "print('第二次')"], capture_output=True)
    assert again.returncode == 0
    assert text in log.read_text(encoding='utf-8')
    assert '第二次' in log.read_text(encoding='utf-8')


def test_missing_command_is_rejected(tmp_path):
    result = subprocess.run([sys.executable, str(SCRIPT), '--log', str(tmp_path/'x.log')],
                            capture_output=True)
    assert result.returncode == 2
    assert not (tmp_path/'x.log').exists()

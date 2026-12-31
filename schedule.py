"""Автозапуск daily.py через launchd (macOS): python3 schedule.py install | uninstall

Повторы безопасны: прогноз пишется один раз. 09:00 - подстраховка, если вечером Mac был выключен.
Время местное, рассчитано на Mac в часовом поясе Москвы. После переноса папки запустить install снова.
"""
import os
import plistlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LABEL = "local.moex-vol.daily"
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
TIMES = [(9, 0), (19, 15), (21, 15), (23, 15)]
DOMAIN = f"gui/{os.getuid()}"

if sys.argv[1:] not in (["install"], ["uninstall"]):
    sys.exit(__doc__)
subprocess.run(["launchctl", "bootout", f"{DOMAIN}/{LABEL}"], capture_output=True)
if sys.argv[1] == "uninstall":
    PLIST.unlink(missing_ok=True)
    print("снято")
else:
    (ROOT / "history").mkdir(exist_ok=True)
    log = str(ROOT / "history" / "daily.log")
    PLIST.write_bytes(plistlib.dumps({
        "Label": LABEL,
        "ProgramArguments": [str(ROOT / ".venv/bin/python"), str(ROOT / "daily.py")],
        "WorkingDirectory": str(ROOT),
        "StartCalendarInterval": [{"Hour": h, "Minute": m} for h, m in TIMES],
        "StandardOutPath": log, "StandardErrorPath": log,
    }))
    subprocess.run(["launchctl", "bootstrap", DOMAIN, str(PLIST)], check=True)
    print("установлено:", PLIST)

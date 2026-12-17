"""Vitis (unified IDE, Python API): platform from gesture_<filter>.xsa + bare-metal app.

    cd vitis_part
    vitis -s gesture_app/build_app.py iir        # or fir / raw

Creates a separate workspace vitis_part/gesture_ws (the group's existing Vitis
components are not touched) with:
    gesture_<filter>_pf    platform component (standalone, ps7_cortexa9_0)
    gesture_<filter>_app   application: gesture_app/main.c + gesture_cfg.h (filter name)
Then open vitis_part/gesture_ws in the Vitis IDE to program the board (Run).
"""
import shutil
import sys
from pathlib import Path

import vitis

kind = (sys.argv[1] if len(sys.argv) > 1 else "iir").lower()
if kind not in ("raw", "fir", "iir"):
    sys.exit("usage: vitis -s gesture_app/build_app.py raw|fir|iir")

here = Path(__file__).resolve().parent                 # vitis_part/gesture_app
vp = here.parent                                       # vitis_part
xsa = vp.parent / "vivado_part" / f"gesture_{kind}.xsa"
if not xsa.exists():
    sys.exit(f"{xsa} not found: run vivado_part/scripts/build_gesture.tcl {kind} first")
ws = vp / "gesture_ws"
pf_name, app_name = f"gesture_{kind}_pf", f"gesture_{kind}_app"
domain = "standalone_ps7_cortexa9_0"

# a workspace folder must be empty or a real Vitis workspace: remove what an
# earlier failed run of this script left (only its _src_* folders)
if ws.exists() and all(p.name.startswith("_src_") for p in ws.iterdir()):
    shutil.rmtree(ws)

# the sources given to the app: main.c + the filter name (outside the workspace)
src = here / "build_src" / kind
src.mkdir(parents=True, exist_ok=True)
shutil.copy(here / "main.c", src / "main.c")
(src / "gesture_cfg.h").write_text(f'#pragma once\n#define FILTER_NAME "{kind.upper()}"\n')

client = vitis.create_client()
client.set_workspace(path=str(ws))

for old in (app_name, pf_name):                        # rebuild from scratch (new .xsa)
    if (ws / old).exists():
        try:
            client.delete_component(name=old)
        except Exception:
            shutil.rmtree(ws / old, ignore_errors=True)

print(f"== platform {pf_name} from {xsa}")
pf = client.create_platform_component(name=pf_name, hw_design=str(xsa), os="standalone",
                                      cpu="ps7_cortexa9_0", domain_name=domain)
pf.build()
xpfm = ws / pf_name / "export" / pf_name / f"{pf_name}.xpfm"

print(f"== application {app_name}")
app = client.create_app_component(name=app_name, platform=str(xpfm), domain=domain,
                                  template="empty_application")
app.import_files(from_loc=str(src), files=["main.c", "gesture_cfg.h"], dest_dir_in_cmp="src")
app.build()

elf = ws / app_name / "build" / f"{app_name}.elf"
print(f"== done: {elf} ({'found' if elf.exists() else 'NOT FOUND, see the build log above'})")
vitis.dispose()

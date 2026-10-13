"""Subprocess helper: print rt/odommodestate position as JSON lines at ~10 Hz.

Isolated in its own process because the fast pybind SDK and cyclonedds-python
cannot coexist: both create CycloneDDS domain 0 and the second initializer in a
process fails ("create domain error" / PreconditionNotMetError — verified both
orders on the Jetson). Needs LD_LIBRARY_PATH -> thirdparty/cyclonedds-install/lib.

    venv/bin/python odom_feed.py <iface>
"""

import json
import os
import sys
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
_SDK_CANDIDATES = (
    os.path.normpath(os.path.join(_HERE, "..", "..", "gear_sonic",
                                  "GR00T-WholeBodyControl",
                                  "external_dependencies", "unitree_sdk2_python")),
)


def main() -> int:
    if len(sys.argv) < 2 or not sys.argv[1]:
        print("usage: odom_feed.py <iface>  (the stream server passes its --iface)",
              file=sys.stderr)
        return 2
    iface = sys.argv[1]
    for cand in _SDK_CANDIDATES:
        if os.path.isdir(cand):
            sys.path.insert(0, cand)
            break
    from unitree_sdk2py.core.channel import (
        ChannelFactoryInitialize,
        ChannelSubscriber,
    )
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    # Battery type, VENDORED. The primary SDK tree lacks unitree_hg's
    # BmsState_ (importing it unguarded kills this feed and takes odometry
    # with it), and the one tree that has it can't import in this venv —
    # so the 15-field IDL dataclass lives here, copied verbatim from the
    # generated _BmsState_.py (typename must match the publisher exactly).
    BmsState_ = None
    try:
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import BmsState_  # noqa: N811
    except ImportError:
        try:
            from dataclasses import dataclass

            import cyclonedds.idl as _idl
            import cyclonedds.idl.annotations as _annotate
            import cyclonedds.idl.types as _types

            @dataclass
            @_annotate.final
            @_annotate.autoid("sequential")
            class BmsState_(_idl.IdlStruct,  # noqa: N801
                            typename="unitree_hg.msg.dds_.BmsState_"):
                version_high: _types.uint8
                version_low: _types.uint8
                fn: _types.uint8
                cell_vol: _types.array[_types.uint16, 40]
                bmsvoltage: _types.array[_types.uint32, 3]
                current: _types.int32
                soc: _types.uint8
                soh: _types.uint8
                temperature: _types.array[_types.int16, 12]
                cycle: _types.uint16
                manufacturer_date: _types.uint16
                bmsstate: _types.array[_types.uint32, 5]
                reserve: _types.array[_types.uint32, 3]
        except Exception:  # noqa: BLE001 — battery is a garnish, never fatal
            BmsState_ = None

    ChannelFactoryInitialize(0, iface)
    latest: dict = {}

    def on_msg(msg):
        latest.update(t=time.time(), position=list(msg.position),
                      yaw=float(msg.imu_state.rpy[2]))

    def on_bms(msg):
        # temperature[12]: NTC probes; 0 / -32768 = unpopulated. Some firmware
        # reports 0.1 degC units — values > 200 get scaled down.
        temps = [t for t in list(msg.temperature) if t not in (0, -32768)]
        tmax = max(temps) if temps else None
        if tmax is not None and tmax > 200:
            tmax = tmax / 10.0
        latest.update(bms={
            "soc": int(msg.soc),
            "current_a": round(int(msg.current) / 1000.0, 2),
            "temp_c": tmax,
            "t": time.time(),
        })

    sub = ChannelSubscriber("rt/odommodestate", SportModeState_)
    sub.Init(on_msg, 10)  # noqa: F841 — hold the subscriber reference
    # battery: topic name differs across firmware — subscribe both spellings;
    # whichever publishes wins (the other stays silent, harmlessly)
    bms_subs = []
    for topic in (("rt/lf/bmsstate", "rt/bmsstate") if BmsState_ else ()):
        try:
            b = ChannelSubscriber(topic, BmsState_)
            b.Init(on_bms, 5)
            bms_subs.append(b)  # noqa: F841 — hold the reference
        except Exception:  # noqa: BLE001 — battery is a garnish, never fatal
            pass
    while True:
        time.sleep(0.1)
        if latest:
            print(json.dumps(latest), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

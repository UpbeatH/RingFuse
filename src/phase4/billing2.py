"""Retain a transient systemd cgroup v2 scope via a temporary D-Bus reference and READY/GO socket handshake."""
import json, os, socket, subprocess, sys, time
from pathlib import Path as P
sys.path.insert(0, str(P(__file__).resolve().parent))
from common import *

try:
    import dbus
except ImportError:
    dbus = None

BUS = "org.freedesktop.systemd1"
UNIT = BUS + ".Unit"


class Billing:
    def __init__(self):
        check(dbus is not None, "python3-dbus is required for systemd D-Bus scope accounting")
        self.c = dbus.SessionBus(private=True)
        self.m = dbus.Interface(self.c.get_object(BUS, "/org/freedesktop/systemd1"), BUS + ".Manager")

    def fetch(self, name):
        p = self.c.get_object(BUS, self.m.GetUnit(name))
        props = dbus.Interface(p, "org.freedesktop.DBus.Properties")
        raw = props.GetAll(UNIT)
        accounting = props.GetAll(BUS + ".Scope")
        return dict(
            unit=str(raw["Id"]),
            state=str(raw["ActiveState"]),
            sub=str(raw["SubState"]),
            invocation=bytes(raw["InvocationID"]).hex(),
            cpu_ns=int(accounting["CPUUsageNSec"]),
            accounting=bool(accounting["CPUAccounting"]),
            enter=int(raw["InactiveEnterTimestampMonotonic"]),
            observed_ns=time.monotonic_ns(),
        )

    def run(self, name, argv, env, pre):
        sock, child = socket.socketpair()
        sock.settimeout(45)
        held = False
        proc = None
        name += ".scope"
        try:
            with child:
                proc = subprocess.Popen(
                    argv + ["--channel", str(child.fileno())],
                    pass_fds=(9, child.fileno()),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                )
            check(sock.recv(8) == b"READY", "scope handshake")
            self.m.RefUnit(name)
            held = True
            before = self.fetch(name)
            check(before["state"] == "active" and before["accounting"] and before["unit"] == name, "unit")
            pre(before)
            sock.sendall(b"GO")
            out, err = proc.communicate()
            after = self.fetch(name)
            check(after["invocation"] == before["invocation"] and after["unit"] == name, "invocation")
            return dict(before=before, after=after, exit=proc.returncode,
                        stdout=out.decode(errors="replace"), stderr=err.decode(errors="replace"))
        finally:
            sock.close()
            if proc is not None and proc.returncode is None:
                proc.communicate()
            if held:
                self.m.UnrefUnit(name)


def handshake():
    check(sys.argv[-2] == "--channel", "channel arg")
    with socket.socket(fileno=int(sys.argv[-1])) as s:
        s.settimeout(180)
        s.sendall(b"READY")
        check(s.recv(4) == b"GO", "no admission")

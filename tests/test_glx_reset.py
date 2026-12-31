# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tt-smi -glx_reset (sysfs, ioctls, UMD and the clock are faked, no hardware)."""

import itertools
import os
import subprocess

import pytest

from tt_smi import reset
from tt_smi.utils import IoctlResetFlags as Flag

ALL = list(range(32))
# Tray 1 = bus 0x0X, 2 = 0x4X, 3 = 0xcX, 4 = 0x8X
BDFS = [
    f"0000:{base + i:02x}:00.0" for base in (0, 0x40, 0xC0, 0x80) for i in range(1, 9)
]
LAST = BDFS[31]  # 0000:88:00.0, tray 4
RESCAN = ("devices/port-0000:88:00.0/rescan", "1")
OK, MARKER, NOT_RESTORED = b"\x06\x04", b"\x40\x00", b"\x00\x00"  # PCI_COMMAND


class Galaxy:
    """32 chips that work, unless a test changes what a reset does to them."""

    def __init__(self, root):
        self.root = root
        self.now = 0.0
        self.ioctls = []  # (flag, device indexes)
        self.tray_resets = 0
        self.writes = []  # sysfs writes
        self.on_tray_reset = self.on_write = self.on_ioctl = lambda *a: None
        self.silent = set()  # chips whose ARC stands still
        self.untrained = set()  # chips whose memory training failed; the ARC runs
        self.eth = (
            {}
        )  # (index, port): its status; port "stuck": its firmware stands still
        self.eth_reads = []
        self.beats = itertools.count(1)
        (root / "devices").mkdir()
        (root / "drivers/tenstorrent").mkdir(parents=True)
        for bdf in BDFS:
            self.add(bdf)

    def dev(self, bdf):
        return self.root / "devices" / bdf

    def add(self, bdf, iommu="DMA-FQ", device_id="0xb140"):
        port = self.root / f"port-{bdf}"
        chip = port / bdf
        node = chip / f"tenstorrent/tenstorrent!{BDFS.index(bdf)}"
        node.mkdir(parents=True, exist_ok=True)
        (chip / "iommu_group").mkdir(exist_ok=True)
        (chip / "iommu_group/type").write_text(iommu)
        (chip / "device").write_text(device_id)
        (node / "tt_heartbeat").write_text("1")
        (self.root / f"{BDFS.index(bdf)}").mkdir(exist_ok=True)
        (self.root / f"{BDFS.index(bdf)}/pids").write_text("")
        for name, value in (
            ("current_link_speed", "32.0 GT/s PCIe"),
            ("current_link_width", "8"),
            ("max_link_width", "8"),
        ):
            (port / name).write_text(value)
        (port / "secondary_bus_number").write_text(f"{int(bdf[5:7], 16)}")
        for link, target in (
            (self.dev(bdf), chip),
            (self.root / "drivers/tenstorrent" / bdf, chip),
            (self.root / "devices" / port.name, port),
        ):
            if not link.is_symlink():
                os.symlink(target, link)
        self.config(bdf, OK)

    def remove(self, bdf):
        self.dev(bdf).unlink()
        (self.root / "drivers/tenstorrent" / bdf).unlink()

    def config(self, bdf, command, vendor=b"\x52\x1e"):
        (self.dev(bdf) / "config").write_bytes(vendor + b"\x40\xb1" + command)

    def sleep(self, seconds):
        self.now += seconds
        for index, bdf in enumerate(BDFS):
            if index not in self.silent and self.dev(bdf).exists():
                path = self.dev(bdf) / f"tenstorrent/tenstorrent!{index}/tt_heartbeat"
                path.write_text(str(next(self.beats)))

    def ioctl(self, ids, flag):
        self.ioctls.append((flag, sorted(ids)))
        return self.on_ioctl(flag, ids) or []

    def tray_reset(self, *_):
        self.tray_resets += 1
        self.on_tray_reset(self.tray_resets)

    def write(self, path, value):
        self.writes.append((path, value))
        self.on_write(path, value)

    def sent(self, flag):
        return [ids for f, ids in self.ioctls if f == flag]

    def create(self, index):  # TTDevice
        chip = type("Chip", (), {})()

        def noc_read32(x, y, addr):
            assert y == 25
            port = x - 20
            self.eth_reads.append((index, port))
            status = self.eth.get((index, port), 1)
            if addr == reset.ETH_HEARTBEAT_ADDR:
                return 7 if status == "stuck" else next(self.beats)
            return 1 if status == "stuck" else status

        def init_tt_device(timeout):
            if index in self.silent:
                raise RuntimeError("ARC not started")
            if index in self.untrained:
                raise RuntimeError("GDDR training failure\nLocation: x.cpp")

        chip.noc_read32 = noc_read32
        chip.init_tt_device = init_tt_device
        return chip

    def run(self, **kwargs):
        with pytest.raises(SystemExit) as exc:
            reset.glx_6u_trays_reset(reinit=False, print_status=False, **kwargs)
        return exc.value.code


@pytest.fixture
def galaxy(tmp_path, monkeypatch):
    fake = Galaxy(tmp_path)
    monkeypatch.setattr(reset, "SYSFS_PCI", str(tmp_path))
    monkeypatch.setattr(reset, "PROC_TENSTORRENT", str(tmp_path))
    monkeypatch.setattr(reset.os, "access", lambda *a: True)
    monkeypatch.setattr(reset.time, "sleep", fake.sleep)
    monkeypatch.setattr(reset.time, "monotonic", lambda: fake.now)
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", fake.tray_reset)
    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", fake.ioctl)
    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: True)
    monkeypatch.setattr(reset, "_write_sysfs_pci", fake.write)
    monkeypatch.setattr(reset, "TTDevice", fake)
    return fake


def test_healthy_galaxy_is_reset_once(galaxy):
    assert galaxy.run() == 0
    assert galaxy.ioctls == [
        (Flag.RESET_PCIE_LINK, ALL),
        (Flag.USER_RESET, ALL),
        (Flag.POST_RESET, ALL),
    ]
    assert galaxy.tray_resets == 1 and not galaxy.writes
    assert galaxy.now < 3


def test_lost_chip_is_named_and_the_others_can_be_used(galaxy, capsys):
    """Issue #302."""
    galaxy.remove(LAST)
    assert galaxy.run() == 1
    assert galaxy.sent(Flag.POST_RESET) == [ALL[:31]] * 3
    assert galaxy.writes == [RESCAN] * 3
    out = capsys.readouterr().out
    assert f"Rescanning the PCIe bus for 1 chip(s): {LAST}\n" in out
    assert f"chip {LAST} (tray 4) did not come back" in out
    assert galaxy.now < 40


def test_chip_that_only_the_third_reset_brings_back(galaxy):
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, OK if n == 3 else MARKER)
    assert galaxy.run() == 0
    assert galaxy.sent(Flag.POST_RESET) == [ALL[:31], ALL[:31], ALL]


@pytest.mark.parametrize("held", [False, True])
def test_rescanned_chip_gets_the_iommu_type_of_the_others(galaxy, capsys, held):
    def on_write(path, value):
        if path == RESCAN[0]:
            galaxy.add(LAST, iommu="identity")
            (galaxy.root / "31/pids").write_text("123\n" if held else "")
        elif path.endswith("type"):
            (galaxy.dev(LAST) / "iommu_group/type").write_text(value)

    galaxy.on_tray_reset = lambda n: n == 1 and galaxy.remove(LAST)
    galaxy.on_write = on_write
    assert galaxy.run() == int(held)
    if held:  # never take the driver from a chip in use
        assert galaxy.writes == [RESCAN]
        assert "another IOMMU type than the others (DMA-FQ)" in capsys.readouterr().out
    else:
        assert galaxy.tray_resets == 1
        assert galaxy.writes[1:] == [
            ("drivers/tenstorrent/unbind", LAST),
            (f"devices/{LAST}/iommu_group/type", "DMA-FQ"),
            ("drivers/tenstorrent/bind", LAST),
        ]


def test_silent_arc_is_named_before_an_odd_iommu_type(galaxy, capsys):
    galaxy.silent = {31}
    (galaxy.dev(LAST) / "iommu_group/type").write_text("identity")
    assert galaxy.run() == 1
    assert f"chip {LAST} (tray 4) has an ARC that" in capsys.readouterr().out


def test_odd_iommu_type_is_changed_only_after_post_reset(galaxy):
    """Before POST_RESET the chip has no BARs: a driver that binds then loses it."""

    def on_write(path, value):
        assert galaxy.sent(Flag.POST_RESET) == [ALL]
        if path.endswith("type"):
            (galaxy.dev(LAST) / "iommu_group/type").write_text(value)

    galaxy.add(LAST, iommu="identity")
    galaxy.on_write = on_write
    assert galaxy.run() == 0
    assert galaxy.tray_resets == 1 and len(galaxy.writes) == 3


def test_pcie_link_that_stayed_down_is_reset(galaxy, capsys):
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, b"\xff\xff", b"\xff\xff")
    galaxy.on_ioctl = lambda flag, ids: ids == [31] and galaxy.config(LAST, OK) and []
    assert galaxy.run() == 0
    assert galaxy.tray_resets == 1
    assert galaxy.sent(Flag.RESET_PCIE_LINK) == [ALL, [31]]
    assert f"PCIe link of 1 chip(s): {LAST}\n" in capsys.readouterr().out


def test_chip_that_was_down_before_is_not_link_reset_first(galaxy):
    galaxy.config(LAST, b"\xff\xff", b"\xff\xff")
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, OK)
    assert galaxy.run() == 0
    assert galaxy.sent(Flag.RESET_PCIE_LINK) == [ALL[:31]]


def test_chip_that_post_reset_did_not_set_up_is_not_read(galaxy, capsys):
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, NOT_RESTORED)
    assert galaxy.run() == 1
    assert not galaxy.eth_reads
    assert f"chip {LAST} (tray 4) did not come back" in capsys.readouterr().out


def test_failed_post_reset_is_an_error(galaxy):
    galaxy.on_ioctl = lambda flag, ids: [5] if flag == Flag.POST_RESET else []
    assert galaxy.run() == 1
    assert galaxy.tray_resets == 3


@pytest.mark.parametrize("repaired", [True, False])
def test_silent_arc_is_set_up_again(galaxy, capsys, repaired):
    galaxy.silent = {31}

    def on_ioctl(flag, ids):
        if repaired and ids == [31] and flag == Flag.POST_RESET:
            galaxy.silent = set()

    galaxy.on_ioctl = on_ioctl
    assert galaxy.run() == int(not repaired)
    assert galaxy.ioctls[3:6] == [
        (Flag.USER_RESET, [31]),
        (Flag.RESET_PCIE_LINK, [31]),
        (Flag.POST_RESET, [31]),
    ]
    assert galaxy.tray_resets == (1 if repaired else 3)
    out = capsys.readouterr().out
    assert f"Resetting 1 chip(s) with a silent ARC: {LAST}\n" in out
    assert ("ARC that does not answer" in out) != repaired


@pytest.mark.parametrize("repaired", [True, False])
def test_failed_memory_training_is_reset_again(galaxy, capsys, repaired):
    galaxy.on_tray_reset = lambda n: setattr(
        galaxy, "untrained", set() if repaired and n == 2 else {31}
    )
    assert galaxy.run() == int(not repaired)
    assert galaxy.tray_resets == (2 if repaired else 3)
    fault = f"chip {LAST} (tray 4) cannot be used (GDDR training failure) after"
    assert fault in capsys.readouterr().out


def test_umd_is_asked_when_there_is_no_heartbeat_file(galaxy):
    # tt-kmd did not add the file for these two; only the ARC of the first one runs
    for index in (3, 4):
        path = f"tenstorrent/tenstorrent!{index}/tt_heartbeat"
        (galaxy.dev(BDFS[index]) / path).unlink()
    galaxy.silent = {4}
    assert reset._silent_arcs(reset._glx_chips()) == [BDFS[4]]


# ASIC 1 of a tray: ports 0-3, 8 and 9 go to cable connectors, 4-7 to chips in the box
@pytest.mark.parametrize("port, status, code", [(4, 0, 1), (4, "stuck", 1), (0, 0, 0)])
def test_ethernet_links_inside_the_box_must_be_up(galaxy, capsys, port, status, code):
    galaxy.eth[0, port] = status
    assert galaxy.run() == code
    fault = f"chip {BDFS[0]} (tray 1) has Ethernet port(s) [{port}] down"
    assert (fault in capsys.readouterr().out) == bool(code)
    assert galaxy.tray_resets == (3 if code else 1)


def test_chip_that_dies_in_the_link_wait_is_not_read_again(galaxy):
    galaxy.eth[0, 4] = reset.ALL_ONES
    assert galaxy.run(tries=1) == 1
    assert galaxy.eth_reads.count((0, 4)) == 2  # status and heartbeat, once


@pytest.mark.parametrize(
    "name, value",
    [("current_link_speed", "2.5 GT/s PCIe"), ("current_link_width", "4")],
)
def test_slow_pcie_link_is_only_a_warning(galaxy, capsys, name, value):
    (galaxy.root / f"port-{LAST}" / name).write_text(value)
    assert galaxy.run() == 0
    assert f"Warning: chip {LAST} has a slow PCIe link" in capsys.readouterr().out
    assert galaxy.tray_resets == 1


def test_wormhole_is_reset_as_before(galaxy, monkeypatch):
    for bdf in BDFS:
        galaxy.add(bdf, device_id="0x401e")
    waits = []
    monkeypatch.setattr(reset, "timed_wait", waits.append)
    monkeypatch.setattr(
        reset, "run_ubb_wait_for_driver_load", lambda: waits.append("driver")
    )
    monkeypatch.setattr(reset, "pci_scan", lambda: ALL)
    monkeypatch.setattr(reset, "_glx_faults", lambda: pytest.fail("checked"))
    galaxy.on_ioctl = lambda flag, ids: [5] if flag == Flag.POST_RESET else []
    assert galaxy.run() == 1
    assert waits == [30, "driver"] and galaxy.tray_resets == 1


def test_ioctl_on_a_vanished_chip_counts_as_failed(monkeypatch):
    def ioctl(index, flag):
        if index == 1:
            raise FileNotFoundError
        return True

    monkeypatch.setattr(reset, "reset_device_ioctl", ioctl)
    assert reset.parallel_reset_device_ioctl([0, 1, 2], Flag.POST_RESET) == [1]


def test_sysfs_write_that_hangs_is_left_behind(monkeypatch, capsys):
    class Tee:
        returncode = None

        def communicate(self, value, timeout):
            raise subprocess.TimeoutExpired("tee", timeout)

    def popen(*args, stdout, stderr, **kwargs):
        # Else a caller that reads our output to the end hangs too
        assert stdout == stderr == subprocess.DEVNULL
        return Tee()

    monkeypatch.setattr(reset.subprocess, "Popen", popen)
    reset._write_sysfs_pci("rescan", "1")
    assert "could not write /sys/bus/pci/rescan" in capsys.readouterr().out

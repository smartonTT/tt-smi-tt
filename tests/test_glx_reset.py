# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tt-smi -glx_reset (sysfs, ioctls, UMD and the clock are faked, no hardware)."""

import errno
import itertools
import os
import shutil

import pytest

from tt_smi import reset
from tt_smi.utils import IoctlResetFlags as Flag

ALL = list(range(32))
# Tray 1 = bus 0x0X, 2 = 0x4X, 3 = 0xcX, 4 = 0x8X
BDFS = [
    f"0000:{base + i:02x}:00.0" for base in (0, 0x40, 0xC0, 0x80) for i in range(1, 9)
]
LAST = BDFS[31]  # 0000:88:00.0, tray 4
OK, MARKER, NOT_RESTORED = b"\x06\x04", b"\x40\x00", b"\x00\x00"  # PCI_COMMAND


class Galaxy:
    """32 chips that work, unless a test changes what a reset does to them."""

    def __init__(self, root):
        self.root = root
        self.now = 0.0
        self.ioctls = []  # (flag, device indexes)
        self.tray_resets = 0
        self.on_tray_reset = self.on_ioctl = lambda *a: None
        self.untrained = set()  # chips whose memory training failed
        # (index, port): its status; "stuck": its firmware stands still
        self.eth = {}
        self.eth_reads = []
        self.beats = itertools.count(1)
        (root / "devices").mkdir()
        (root / "drivers/tenstorrent").mkdir(parents=True)
        for bdf in BDFS:
            self.add(bdf)

    def dev(self, bdf):
        return self.root / "devices" / bdf

    def add(self, bdf, device_id="0xb140"):
        chip = self.dev(bdf)
        (chip / f"tenstorrent/tenstorrent!{BDFS.index(bdf)}").mkdir(
            parents=True, exist_ok=True
        )
        (chip / "device").write_text(device_id)
        link = self.root / "drivers/tenstorrent" / bdf
        if not link.is_symlink():
            os.symlink(chip, link)
        self.config(bdf, OK)

    def remove(self, bdf):
        shutil.rmtree(self.dev(bdf))
        (self.root / "drivers/tenstorrent" / bdf).unlink()

    def config(self, bdf, command, vendor=b"\x52\x1e"):
        (self.dev(bdf) / "config").write_bytes(vendor + b"\x40\xb1" + command)

    def sleep(self, seconds):
        self.now += seconds

    def ioctl(self, ids, flag):
        self.ioctls.append((flag, sorted(ids)))
        return self.on_ioctl(flag, ids) or []

    def tray_reset(self, *_):
        self.tray_resets += 1
        self.on_tray_reset(self.tray_resets)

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
    monkeypatch.setattr(reset.os, "access", lambda *a: True)
    monkeypatch.setattr(reset.time, "sleep", fake.sleep)
    monkeypatch.setattr(reset.time, "monotonic", lambda: fake.now)
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", fake.tray_reset)
    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", fake.ioctl)
    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: True)
    monkeypatch.setattr(reset, "TTDevice", fake)
    return fake


def test_healthy_galaxy_is_reset_once(galaxy):
    assert galaxy.run() == 0
    assert galaxy.ioctls == [
        (Flag.RESET_PCIE_LINK, ALL),
        (Flag.USER_RESET, ALL),
        (Flag.POST_RESET, ALL),
    ]
    assert galaxy.tray_resets == 1
    assert galaxy.now < 3


def test_lost_chip_is_named_and_the_others_can_be_used(galaxy, capsys):
    """Issue #302."""
    galaxy.remove(LAST)
    assert galaxy.run() == 1
    assert galaxy.sent(Flag.POST_RESET) == [ALL[:31]]  # down before: no new try
    out = capsys.readouterr().out
    assert f"chip {LAST} (tray 4) did not come back" in out
    assert galaxy.now < 20


def test_chip_that_only_the_second_reset_brings_back(galaxy):
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, OK if n == 2 else MARKER)
    assert galaxy.run() == 0
    assert galaxy.sent(Flag.POST_RESET) == [ALL[:31], ALL]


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


def test_chip_that_the_tray_reset_missed_is_not_link_reset(galaxy):
    """A link reset clears the marker too, so the chip would pass for a reset one."""
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, MARKER)
    assert galaxy.run() == 1
    assert [31] not in galaxy.sent(Flag.RESET_PCIE_LINK)


@pytest.mark.parametrize("code, raised", [(errno.ENODEV, False), (errno.EBUSY, True)])
def test_ioctl_on_a_chip_that_dropped_off_the_bus(monkeypatch, code, raised):
    def ioctl(index, flag):
        if index == 1:
            raise OSError(code, "")
        return True

    monkeypatch.setattr(reset, "reset_device_ioctl", ioctl)
    if raised:
        with pytest.raises(OSError):
            reset.parallel_reset_device_ioctl([0, 1], Flag.POST_RESET)
    else:
        assert reset.parallel_reset_device_ioctl([0, 1], Flag.POST_RESET) == [1]


def test_chip_that_post_reset_did_not_set_up_is_not_read(galaxy, capsys):
    galaxy.on_tray_reset = lambda n: galaxy.config(LAST, NOT_RESTORED)
    assert galaxy.run() == 1
    assert not galaxy.eth_reads
    assert f"chip {LAST} (tray 4) did not come back" in capsys.readouterr().out


def test_failed_post_reset_is_an_error(galaxy):
    galaxy.on_ioctl = lambda flag, ids: [5] if flag == Flag.POST_RESET else []
    assert galaxy.run() == 1
    assert galaxy.tray_resets == 2


def test_chip_that_did_not_start_is_reset_again(galaxy, capsys):
    galaxy.on_tray_reset = lambda n: setattr(galaxy, "untrained", {31} if n == 1 else ())
    assert galaxy.run() == 0
    assert galaxy.tray_resets == 2
    fault = f"chip {LAST} (tray 4) cannot be used (GDDR training failure) after"
    assert fault in capsys.readouterr().out


def test_no_new_try_after_a_minute(galaxy):
    """tt-kmd 2.13 waits up to 60 s in POST_RESET for a chip whose ARC does not start."""

    def on_ioctl(flag, ids):
        if flag == Flag.POST_RESET:
            galaxy.now += 60
            return [5]

    galaxy.on_ioctl = on_ioctl
    assert galaxy.run() == 1
    assert galaxy.tray_resets == 1


# ASIC 1 of a tray: ports 0-3, 8 and 9 go to cable connectors, 4-7 to chips in the box
@pytest.mark.parametrize("port, status, code", [(4, 0, 1), (4, "stuck", 1), (0, 0, 0)])
def test_ethernet_links_inside_the_box_must_be_up(galaxy, capsys, port, status, code):
    galaxy.eth[0, port] = status
    assert galaxy.run() == code
    fault = f"chip {BDFS[0]} (tray 1) has Ethernet port(s) [{port}] down"
    assert (fault in capsys.readouterr().out) == bool(code)
    assert galaxy.tray_resets == (2 if code else 1)


def test_chip_that_dies_in_the_link_wait_is_not_read_again(galaxy):
    galaxy.eth[0, 4] = reset.ALL_ONES
    assert galaxy.run(retry=False) == 1
    assert galaxy.eth_reads.count((0, 4)) == 2  # status and heartbeat, once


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

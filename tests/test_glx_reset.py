# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the chip recount in tt-smi -glx_reset (sysfs and ioctls faked, no hardware)."""

import datetime
import itertools
import os
import shutil
import time

import pytest

from tt_smi import reset

# BH Galaxy: tray 1 = bus 0x0X, tray 2 = 0x4X, tray 3 = 0xcX, tray 4 = 0x8X.
GALAXY_BDFS = [
    f"0000:{base + i:02x}:00.0"
    for base in (0x00, 0x40, 0x80, 0xC0)
    for i in range(1, 9)
]
# PCI_COMMAND (config bytes 4-5): bit 6 is tt-kmd's reset marker, set by USER_RESET;
# bit 1 (memory space) is on again once tt-kmd restored the chip.
CMD_CLEAR = b"\x06\x04"
CMD_MARKER = b"\x40\x00"


def add_chip(sysfs, index, bdf):
    dev = sysfs / "devices" / bdf
    (dev / "tenstorrent" / f"tenstorrent!{index}").mkdir(parents=True)
    (dev / "vendor").write_text("0x1e52\n")
    (dev / "device").write_text("0xb140\n")
    (dev / "config").write_bytes(b"\x52\x1e\x40\xb1" + CMD_CLEAR)
    os.symlink(sysfs / "drivers" / "tenstorrent", dev / "driver")


def set_marker(galaxy, bdfs, on):
    for bdf in bdfs:
        (galaxy / "devices" / bdf / "config").write_bytes(
            b"\x52\x1e\x40\xb1" + (CMD_MARKER if on else CMD_CLEAR)
        )


class FakeDevice:
    """Chip whose Ethernet ports are all up, unless ports[chip] says otherwise."""

    beats = itertools.count()
    ports = {}  # chip: (port, its status, or an exception for the whole chip)
    stuck = {}  # chip: port whose firmware stands still

    @classmethod
    def create(cls, index):
        device = cls()
        device.index = index
        device.port, device.status = cls.ports.get(index, (0, 1))
        if isinstance(device.status, Exception):
            raise device.status
        return device

    def init_tt_device(self, timeout):
        assert isinstance(timeout, datetime.timedelta)  # an int is a TypeError in UMD

    def get_arc_telemetry_reader(self):
        return self

    def read_entry(self, tag):
        assert tag == 32
        return next(self.beats)

    def noc_read32(self, x, y, addr):
        assert y == 25 and 20 <= x <= 29
        if addr == 0x7CC70:
            return 7 if self.stuck.get(self.index) == x - 20 else next(self.beats)
        assert addr == 0x7CC04
        return self.status if x - 20 == self.port else 1


@pytest.fixture
def fake_galaxy(tmp_path, monkeypatch):
    """Fake sysfs with 32 chips (device nodes 0-31) and every hardware step stubbed out."""
    (tmp_path / "drivers" / "tenstorrent").mkdir(parents=True)
    (tmp_path / "dev").mkdir()
    for index, bdf in enumerate(GALAXY_BDFS):
        add_chip(tmp_path, index, bdf)
        (tmp_path / "dev" / str(index)).touch()
        (tmp_path / "proc" / str(index)).mkdir(parents=True)
        (tmp_path / "proc" / str(index) / "pids").touch()
    monkeypatch.setattr(reset, "SYSFS_PCI", str(tmp_path))
    monkeypatch.setattr(reset, "DEV_TENSTORRENT", str(tmp_path / "dev"))
    monkeypatch.setattr(reset, "PROC_TENSTORRENT", str(tmp_path / "proc"))
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda *a: None)
    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: False)
    monkeypatch.setattr(reset, "GLX_RECOUNT_TIMEOUT_S", 0)
    monkeypatch.setattr(reset, "GLX_LAST_RECOUNT_TIMEOUT_S", 0)
    monkeypatch.setattr(reset, "GLX_RESCAN_TIMEOUT_S", 0)
    monkeypatch.setattr(reset, "GLX_LINK_SPEED_TIMEOUT_S", 0)
    monkeypatch.setattr(reset, "GLX_ARC_TIMEOUT_S", 0.05)
    monkeypatch.setattr(reset, "_rescan_pci", lambda: None)
    monkeypatch.setattr(reset, "TTDevice", FakeDevice)
    monkeypatch.setattr(FakeDevice, "ports", {})
    monkeypatch.setattr(FakeDevice, "stuck", {})
    ioctls = []
    monkeypatch.setattr(
        reset,
        "parallel_reset_device_ioctl",
        lambda ids, flag: ioctls.append((flag, list(ids))) or [],
    )
    monkeypatch.setattr(
        reset.time, "sleep", lambda s: pytest.fail("fixed sleep in the reset")
    )
    return tmp_path, ioctls


def beat_function(galaxy, bdfs):
    """Give these chips a tt_heartbeat file; each call of the result moves them all."""
    paths = [
        galaxy / f"devices/{bdf}/tenstorrent/tenstorrent!{GALAXY_BDFS.index(bdf)}"
        for bdf in bdfs
    ]
    count = iter(range(10**6))

    def beat(*_):
        n = str(next(count))
        for path in paths:
            (path / "tt_heartbeat").write_text(n)

    beat()
    return beat


def run_reset(**kwargs):
    with pytest.raises(SystemExit) as exc:
        reset.glx_6u_trays_reset(reinit=False, print_status=False, **kwargs)
    return exc.value.code


@pytest.fixture
def galaxy(fake_galaxy):
    return fake_galaxy[0]


@pytest.fixture
def post_reset_ids(fake_galaxy):
    """POST_RESET calls so far, one list of device nodes per call."""
    ioctls = fake_galaxy[1]
    return lambda: [
        ids for flag, ids in ioctls if flag == reset.IoctlResetFlags.POST_RESET
    ]


def test_all_chips_back_posts_reset_once_each(post_reset_ids):
    assert run_reset() == 0
    assert post_reset_ids() == [list(range(32))]


def test_post_reset_waits_until_every_chip_cleared_its_reset_marker(
    galaxy, post_reset_ids, monkeypatch
):
    set_marker(galaxy, GALAXY_BDFS, True)
    monkeypatch.setattr(reset, "GLX_RECOUNT_TIMEOUT_S", 120)
    seen = []

    def clear_some_more(seconds):
        seen.append(seconds)
        set_marker(galaxy, GALAXY_BDFS[: 8 * len(seen)], False)

    monkeypatch.setattr(reset.time, "sleep", clear_some_more)
    assert run_reset() == 0
    assert seen == [1, 1, 1, 1]
    assert post_reset_ids() == [list(range(32))]


def test_chip_lost_by_the_first_reset_is_brought_back_by_the_second(
    galaxy, post_reset_ids, monkeypatch, capsys
):
    config = galaxy / "devices" / "0000:42:00.0" / "config"
    alive = config.read_bytes()
    resets = []

    def ipmi_reset(*args):
        resets.append(args)
        config.write_bytes(b"\xff" * 6 if len(resets) == 1 else alive)

    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", ipmi_reset)
    assert run_reset() == 0
    assert len(resets) == 2
    assert post_reset_ids() == [[i for i in range(32) if i != 9], list(range(32))]
    out = capsys.readouterr().out
    assert "0000:42:00.0 (tray 2)" in out
    assert "Resetting again (try 2 of 3)" in out


def test_failed_post_reset_is_reset_again_and_fails_after_the_last_try(
    fake_galaxy, monkeypatch
):
    calls = []

    def ioctl(ids, flag):
        calls.append(flag)
        return [9] if flag == reset.IoctlResetFlags.POST_RESET else []

    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", ioctl)
    assert run_reset() == 1
    assert calls.count(reset.IoctlResetFlags.POST_RESET) == reset.GLX_RESET_TRIES


@pytest.mark.parametrize("answers_after_reset, code", [(2, 0), (99, 1)])
def test_silent_arc_is_reset_again(
    galaxy, monkeypatch, capsys, answers_after_reset, code
):
    silent = beat_function(galaxy, ["0000:c3:00.0"])
    others = beat_function(galaxy, [b for b in GALAXY_BDFS if b != "0000:c3:00.0"])
    resets = []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))
    monkeypatch.setattr(
        reset.time,
        "sleep",
        lambda s: others() or len(resets) >= answers_after_reset and silent(),
    )
    assert run_reset() == code
    assert len(resets) == min(answers_after_reset, reset.GLX_RESET_TRIES)
    out = capsys.readouterr().out
    assert "chip 0000:c3:00.0 (tray 3) ARC does not answer" in out


def test_chip_that_never_returns_is_named_by_bdf_and_tray(
    fake_galaxy, post_reset_ids, capsys
):
    galaxy, ioctls = fake_galaxy
    (galaxy / "devices" / "0000:47:00.0" / "config").write_bytes(b"\xff\xff\xff\xff")
    assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
    out = capsys.readouterr().out
    assert "0000:47:00.0 (tray 2)" in out
    assert "Only 31/32 chips back." in out
    assert post_reset_ids() == [[i for i in range(32) if i != 14]] * 3
    # no link reset with a tt-kmd older than 2.7.0
    assert reset.IoctlResetFlags.RESET_PCIE_LINK not in [flag for flag, _ in ioctls]


def test_chip_that_never_clears_the_reset_marker_is_named(
    galaxy, post_reset_ids, capsys
):
    set_marker(galaxy, ["0000:47:00.0"], True)
    assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
    assert "0000:47:00.0 (tray 2)" in capsys.readouterr().out
    assert 14 not in post_reset_ids()[0]


def test_chip_without_its_device_file_yet_is_not_sent_post_reset(
    galaxy, post_reset_ids, capsys
):
    (galaxy / "dev" / "14").unlink()
    assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
    assert "0000:47:00.0 (tray 2)" in capsys.readouterr().out
    assert 14 not in post_reset_ids()[0]


def test_missing_tray_names_all_its_chips(galaxy, post_reset_ids, capsys):
    tray_3 = [b for b in GALAXY_BDFS if int(b[5:7], 16) & 0xF0 == 0xC0]
    for bdf in tray_3:
        (galaxy / "devices" / bdf / "driver").unlink()
    assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
    out = capsys.readouterr().out
    assert all(f"{bdf} (tray 3)" in out for bdf in tray_3)
    assert "Only 24/32 chips back." in out
    assert len(post_reset_ids()[0]) == 24


def test_chip_off_the_bus_is_found_by_a_rescan_after_the_reset(
    galaxy, post_reset_ids, monkeypatch
):
    shutil.rmtree(galaxy / "devices" / "0000:86:00.0")
    index = GALAXY_BDFS.index("0000:86:00.0")
    steps = []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: steps.append("reset"))

    def rescan():
        steps.append("rescan")
        add_chip(galaxy, index, "0000:86:00.0")

    monkeypatch.setattr(reset, "_rescan_pci", rescan)
    assert run_reset() == 0
    assert steps == ["reset", "rescan"]
    assert post_reset_ids() == [list(range(32))]


def set_iommu_type(galaxy, bdf, iommu_type):
    group = galaxy / "devices" / bdf / "iommu_group"
    group.mkdir(exist_ok=True)
    (group / "type").write_text(iommu_type + "\n")


@pytest.mark.parametrize("refused", ["", "in use", "unbind", "type", "bind"])
def test_rescanned_chip_gets_the_iommu_type_of_the_others(
    fake_galaxy, monkeypatch, refused
):
    galaxy, ioctls = fake_galaxy
    lost = "0000:86:00.0"
    index = GALAXY_BDFS.index(lost)
    for bdf in GALAXY_BDFS[:12]:  # also when most chips have the wrong one
        set_iommu_type(galaxy, bdf, "identity")
    for bdf in GALAXY_BDFS[12:]:
        set_iommu_type(galaxy, bdf, "DMA-FQ")
    for bdf in [*GALAXY_BDFS[:12], lost]:
        shutil.rmtree(galaxy / "devices" / bdf)
    if refused == "in use":
        (galaxy / "proc" / str(index) / "pids").write_text("1234\n")

    def rescan():
        for bdf in [*GALAXY_BDFS[:12], lost]:
            if not (galaxy / "devices" / bdf).exists():
                add_chip(galaxy, GALAXY_BDFS.index(bdf), bdf)
                set_iommu_type(galaxy, bdf, "identity")

    writes = []

    def write(path, value):
        step = path.split("/")[-1]
        bdf = path.split("/")[1] if step == "type" else value
        driver = galaxy / "devices" / bdf / "driver"
        if bdf == lost:
            assert len(ioctls) == 1  # USER_RESET: nothing has opened the chip yet
            writes.append(step)
            if step == refused:
                return "failed"
        if step == "unbind":
            driver.unlink()
        elif step == "bind" and not driver.is_symlink():
            driver.symlink_to(galaxy / "drivers" / "tenstorrent")
        elif step == "type":
            assert not driver.is_symlink()
            (galaxy / path).write_text(value)
        return ""

    monkeypatch.setattr(reset, "_rescan_pci", rescan)
    monkeypatch.setattr(reset, "_write_sysfs_pci", write)
    code = run_reset(tries=1)
    assert code == {"": 0, "bind": reset.GLX_EXIT_CHIPS_MISSING}.get(refused, 1)
    assert writes == {
        "in use": [],
        "unbind": ["unbind", "bind"],
    }.get(refused, ["unbind", "type", "bind"])


def test_no_more_iommu_type_changes_after_a_blocked_write(galaxy, monkeypatch):
    lost = GALAXY_BDFS[5:8]
    for bdf in GALAXY_BDFS:
        set_iommu_type(galaxy, bdf, "DMA-FQ")
    for bdf in lost:
        shutil.rmtree(galaxy / "devices" / bdf)

    def rescan():
        for bdf in lost:
            add_chip(galaxy, GALAXY_BDFS.index(bdf), bdf)
            set_iommu_type(galaxy, bdf, "identity")

    writes, resets = [], []

    def write(path, value):
        writes.append(path.split("/")[-1])
        if writes[-1] == "unbind":
            (galaxy / "devices" / value / "driver").unlink()
            return ""
        return "not done after 30 s" if writes[-1] == "type" else "failed"

    monkeypatch.setattr(reset, "_rescan_pci", rescan)
    monkeypatch.setattr(reset, "_write_sysfs_pci", write)
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))
    assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
    assert (len(resets), writes) == (3, ["unbind", "type", "bind"])


def test_late_chip_gets_its_iommu_type_in_the_next_try(galaxy, monkeypatch):
    lost, stayed = GALAXY_BDFS[5], GALAXY_BDFS[6]
    for bdf in GALAXY_BDFS:
        set_iommu_type(galaxy, bdf, "DMA-FQ")
    set_iommu_type(galaxy, stayed, "identity")  # not lost: only reported
    shutil.rmtree(galaxy / "devices" / lost)

    def rescan():
        add_chip(galaxy, 5, lost)
        set_iommu_type(galaxy, lost, "identity")
        set_marker(galaxy, [lost], True)  # not back yet

    resets, changed = [], []

    def ipmi_reset():
        resets.append(1)
        if len(resets) == 2:
            set_marker(galaxy, [lost], False)

    def change(bdf, index, iommu_type):
        changed.append(bdf)
        set_iommu_type(galaxy, bdf, iommu_type)
        return True

    monkeypatch.setattr(reset, "_rescan_pci", rescan)
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", ipmi_reset)
    monkeypatch.setattr(reset, "_set_glx_iommu_type", change)
    assert run_reset() == 1
    assert (len(resets), changed) == (2, [lost])


@pytest.mark.parametrize("odd", [1, 32])
def test_mixed_iommu_types_are_an_error(galaxy, monkeypatch, capsys, odd):
    """Not when all chips have one type."""
    for i, bdf in enumerate(GALAXY_BDFS):
        set_iommu_type(galaxy, bdf, "identity" if i < odd else "DMA-FQ")
    resets = []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))
    monkeypatch.setattr(reset, "_write_sysfs_pci", lambda *a: pytest.fail("write"))
    assert run_reset() == (1 if odd == 1 else 0)
    assert len(resets) == 1  # another reset does not change the type
    error = f"Error: chip {GALAXY_BDFS[0]} does not have the IOMMU type DMA-FQ"
    assert (error in capsys.readouterr().out) == (odd == 1)


def test_no_chip_is_opened_before_the_reset(galaxy, monkeypatch):
    steps = []  # reading a hung chip can crash the host
    create = FakeDevice.create
    monkeypatch.setattr(
        FakeDevice, "create", lambda index: steps.append("open") or create(index)
    )
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: steps.append("reset"))
    assert run_reset() == 0
    assert steps[0] == "reset"
    assert set(steps[1:]) == {"open"}


@pytest.mark.parametrize("answer", [RuntimeError("hung"), 0xFFFFFFFF])
def test_chip_that_dies_in_the_link_wait_is_not_read_again(
    galaxy, monkeypatch, capsys, answer
):
    opened = []
    create = FakeDevice.create
    monkeypatch.setattr(
        FakeDevice, "create", lambda index: opened.append(index) or create(index)
    )
    monkeypatch.setattr(reset, "_glx_silent_arcs", lambda present: ([], set()))
    FakeDevice.ports[3] = 8, 0  # a cable port in training: keeps the wait going

    def die(_):
        FakeDevice.ports[9] = 8, answer

    monkeypatch.setattr(reset.time, "sleep", die)
    with pytest.raises(SystemExit) as exc:
        reset.glx_6u_trays_reset(reinit=False, tries=1)
    assert exc.value.code == 1
    # Two looks at every chip before the wait
    assert sorted(opened[:64]) == sorted([*range(32)] * 2)
    assert opened[64:].index(9) == len(opened) - 65  # chip 9 is the last one opened
    assert "chip 0000:42:00.0 (tray 2) stopped answering" in capsys.readouterr().out


def test_dead_chips_heartbeat_is_not_read_again(galaxy, monkeypatch):
    present = {bdf: i for i, bdf in enumerate(GALAXY_BDFS)}
    beat = beat_function(galaxy, GALAXY_BDFS)
    dead = galaxy / "devices/0000:42:00.0/tenstorrent/tenstorrent!9/tt_heartbeat"
    dead.write_text("4294967295\n")
    # moves all: a second read of the dead chip would count it as alive
    monkeypatch.setattr(reset.time, "sleep", beat)
    assert reset._glx_silent_arcs(present) == (["0000:42:00.0"], {"0000:42:00.0"})


def test_dead_chip_is_not_set_up_again(galaxy, monkeypatch):
    beat = beat_function(galaxy, GALAXY_BDFS)
    dead = galaxy / "devices/0000:42:00.0/tenstorrent/tenstorrent!9/tt_heartbeat"
    dead.write_text("4294967295\n")
    ids_sent = []
    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: True)
    monkeypatch.setattr(
        reset, "parallel_reset_device_ioctl", lambda ids, f: ids_sent.append(ids) or []
    )
    monkeypatch.setattr(
        reset.time, "sleep", lambda s: beat() or dead.write_text("4294967295\n")
    )
    with pytest.raises(SystemExit) as exc:
        reset.glx_6u_trays_reset(reinit=False, tries=1)
    assert exc.value.code == 1
    assert ids_sent == [list(range(32))] * 3  # the tray reset's own ioctls only


def test_chip_that_failed_post_reset_is_not_read(galaxy, monkeypatch):
    monkeypatch.setattr(
        reset,
        "parallel_reset_device_ioctl",
        lambda ids, flag: [9] if flag == reset.IoctlResetFlags.POST_RESET else [],
    )
    read = []
    monkeypatch.setattr(
        reset, "_glx_silent_arcs", lambda p: read.extend(p) or ([], set())
    )
    monkeypatch.setattr(FakeDevice, "create", lambda i: pytest.fail("chip opened"))
    with pytest.raises(SystemExit) as exc:
        reset.glx_6u_trays_reset(reinit=False, tries=1)
    assert exc.value.code == 1
    assert sorted(read) == sorted(set(GALAXY_BDFS) - {"0000:42:00.0"})


def test_blocked_rescan_does_not_block_the_reset(monkeypatch, tmp_path, capsys):
    sudo = tmp_path / "sudo"
    sudo.write_text("#!/bin/sh\nexec sleep 5\n")
    sudo.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setattr(reset, "GLX_SYSFS_WRITE_TIMEOUT_S", 0.2)
    start = time.monotonic()
    reset._rescan_pci()
    assert time.monotonic() - start < 3
    assert "PCI rescan not done" in capsys.readouterr().out


def test_tries_limits_the_resets(galaxy, monkeypatch):
    shutil.rmtree(galaxy / "devices" / "0000:86:00.0")
    resets = []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))
    with pytest.raises(SystemExit):
        reset.glx_6u_trays_reset(reinit=False, tries=1)
    assert len(resets) == 1


def test_chip_already_off_the_bus_before_the_reset_is_named(
    galaxy, post_reset_ids, capsys
):
    shutil.rmtree(galaxy / "devices" / "0000:86:00.0")
    assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
    out = capsys.readouterr().out
    assert "0000:86:00.0 (tray 4)" in out
    assert "Only 31/32 chips back." in out
    assert len(post_reset_ids()[0]) == 31


@pytest.mark.parametrize("with_file", (0, 31))
@pytest.mark.parametrize("arc", ("runs", "frozen", "all ones", "gives up"))
def test_chip_without_heartbeat_file_is_asked_through_umd(
    galaxy, monkeypatch, capsys, with_file, arc
):
    # tt-kmd adds the file only when it loads, and only for a chip whose ARC answers then
    beat = beat_function(galaxy, GALAXY_BDFS[:with_file])
    monkeypatch.setattr(reset.time, "sleep", beat)
    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: True)
    reads, again = [], []

    def ioctl(ids, flag):
        if len(ids) < 32:
            again.append(ids)
        return []

    def init_tt_device(device, timeout):
        assert isinstance(timeout, datetime.timedelta)  # an int is a TypeError in UMD
        if arc == "gives up":  # hung PCIe link or NOC, or the ARC does not start
            reads.append(1)
            raise RuntimeError("Device 0: PCIe hang detected")

    def read_entry(device, tag):
        reads.append(1)
        return {"runs": len(reads), "frozen": 7, "all ones": 0xFFFFFFFF}[arc]

    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", ioctl)
    monkeypatch.setattr(FakeDevice, "init_tt_device", init_tt_device)
    monkeypatch.setattr(FakeDevice, "read_entry", read_entry)
    assert run_reset() == int(arc != "runs")
    silent = 0 if arc == "runs" else 32 - with_file
    out = capsys.readouterr().out
    assert out.count("ARC does not answer") == silent * reset.GLX_RESET_TRIES
    if arc in ("all ones", "gives up"):  # not read or set up again in that try
        assert not again
        assert len(reads) == silent * reset.GLX_RESET_TRIES


def test_every_chip_is_reset_when_umd_sees_only_some(fake_galaxy, monkeypatch):
    # TT_VISIBLE_DEVICES hides chips from UMD, but the tray reset hits them all
    monkeypatch.setattr(reset.PCIDevice, "enumerate_devices", lambda: [3])
    with pytest.raises(SystemExit) as exc:
        reset.glx_6u_trays_reset(reinit=False, print_status=False, use_umd=True)
    assert exc.value.code == 0
    everyone = list(range(32))
    assert fake_galaxy[1] == [
        (reset.IoctlResetFlags.USER_RESET, everyone),
        (reset.IoctlResetFlags.POST_RESET, everyone),
    ]


@pytest.mark.parametrize("config", (b"\x52\x1e\x40\xb1\x00\x00", b"\xff" * 6))
def test_chip_the_driver_did_not_restore_is_not_read(
    galaxy, monkeypatch, capsys, config
):
    def ioctl(ids, flag):
        if flag == reset.IoctlResetFlags.POST_RESET:
            (galaxy / "devices/0000:42:00.0/config").write_bytes(config)
        return []

    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", ioctl)
    opened = []
    create = FakeDevice.create
    monkeypatch.setattr(FakeDevice, "create", lambda i: opened.append(i) or create(i))
    with pytest.raises(SystemExit) as exc:
        reset.glx_6u_trays_reset(reinit=False, tries=1)
    assert exc.value.code == 1
    assert set(opened) == set(range(32)) - {9}
    assert "chip 0000:42:00.0 (tray 2) was not set up" in capsys.readouterr().out


def test_without_any_device_node_the_trays_are_still_reset(galaxy, monkeypatch):
    shutil.rmtree(galaxy / "dev")  # every chip off the bus

    def tray_reset():
        (galaxy / "dev").mkdir()
        for index in range(32):
            (galaxy / "dev" / str(index)).touch()

    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", tray_reset)
    assert run_reset() == 0


def test_failed_rescan_is_reported(monkeypatch, tmp_path, capsys):
    sudo = tmp_path / "sudo"
    sudo.write_text("#!/bin/sh\nexit 1\n")
    sudo.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    reset._rescan_pci()
    assert "PCI rescan failed" in capsys.readouterr().out


def fake_link_resets(monkeypatch, on_link_reset):
    """Links are reset on this Galaxy: on_link_reset(ids) returns the ids that stay down.
    Returns the list of the ids of every call."""
    calls = []

    def ioctl(ids, flag):
        if flag != reset.IoctlResetFlags.RESET_PCIE_LINK:
            return []
        calls.append(list(ids))
        return on_link_reset(ids)

    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: True)
    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", ioctl)
    return calls


@pytest.mark.parametrize("comes_back_with", (1, 3, None))
def test_link_down_after_the_tray_reset_is_reset_up_to_3_times(
    galaxy, monkeypatch, comes_back_with
):
    config = galaxy / "devices" / GALAXY_BDFS[17] / "config"
    alive = config.read_bytes()
    tray_resets = []

    def tray_reset():
        tray_resets.append(1)
        config.write_bytes(b"\xff" * 6)

    def link_reset(ids):
        if ids == [17] and calls.count([17]) == comes_back_with:
            config.write_bytes(alive)
        return [] if config.read_bytes() == alive else ids

    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", tray_reset)
    calls = fake_link_resets(monkeypatch, link_reset)
    if comes_back_with:
        assert run_reset() == 0
        assert calls.count([17]) == comes_back_with
        assert len(tray_resets) == 1
    else:
        assert run_reset() == reset.GLX_EXIT_CHIPS_MISSING
        assert calls.count([17]) == 3 * len(tray_resets) == 9


def link_function(galaxy, bdf):
    """Put this chip below a PCIe port of x8 at 32 GT/s; the result sets the link's
    speed and width as the port shows them."""
    port = galaxy / "port"
    port.mkdir()
    shutil.move(galaxy / "devices" / bdf, port / bdf)
    os.symlink(port / bdf, galaxy / "devices" / bdf)
    (port / "max_link_width").write_text("8\n")

    def link(speed, width):
        (port / "current_link_speed").write_text(f"{speed} GT/s PCIe\n")
        (port / "current_link_width").write_text(f"{width}\n")

    return link


@pytest.mark.parametrize("slow", (("2.5", 8), ("8.0", 8), ("32.0", 4)))
@pytest.mark.parametrize("normal_after", (1, 3, 4, None))
def test_slow_link_is_treated_like_a_link_that_is_down(
    galaxy, monkeypatch, capsys, slow, normal_after
):
    link = link_function(galaxy, "0000:46:00.0")
    chip = GALAXY_BDFS.index("0000:46:00.0")
    tray_resets = []

    def tray_reset():
        tray_resets.append(1)
        link(*slow)

    def link_reset(ids):
        if ids == [chip] and calls.count([chip]) == normal_after:
            link("16.0", 8)  # some boxes run their links at this speed on purpose
        return []

    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", tray_reset)
    calls = fake_link_resets(monkeypatch, link_reset)
    assert run_reset() == (0 if normal_after else 1)
    assert calls.count([chip]) == (normal_after or 9)
    assert len(tray_resets) == {1: 1, 3: 1, 4: 2, None: 3}[normal_after]
    named = (
        f"chip 0000:46:00.0 (tray 2) has a slow PCIe link ({slow[0]} GT/s x{slow[1]})"
    )
    assert (named in capsys.readouterr().out) == (len(tray_resets) > 1)


def test_link_still_speeding_up_is_not_slow(galaxy, monkeypatch):
    link = link_function(galaxy, "0000:46:00.0")
    link("2.5", 8)
    monkeypatch.setattr(reset, "GLX_LINK_SPEED_TIMEOUT_S", 2)
    monkeypatch.setattr(reset.time, "sleep", lambda s: link("32.0", 8))
    calls = fake_link_resets(monkeypatch, lambda ids: [])
    assert run_reset() == 0
    assert calls == [list(range(32))]


def test_ioctl_on_a_vanished_chip_counts_as_failed(monkeypatch):
    def ioctl(interface_id, flag):
        if interface_id == 3:
            raise OSError(19, "No such device")
        return True

    monkeypatch.setattr(reset, "reset_device_ioctl", ioctl)
    assert reset.parallel_reset_device_ioctl([1, 2, 3], 0) == [3]


def test_wormhole_keeps_the_30_s_wait_and_skips_the_arc_check(galaxy, monkeypatch):
    for bdf in GALAXY_BDFS:
        (galaxy / "devices" / bdf / "device").write_text("0x401e\n")
    beat_function(galaxy, GALAXY_BDFS)
    slept = []
    monkeypatch.setattr(reset.time, "sleep", slept.append)
    assert run_reset() == 0
    assert slept == [30]


def test_wormhole_with_every_chip_off_the_bus_before_the_reset(galaxy, monkeypatch):
    for bdf in GALAXY_BDFS:
        (galaxy / "devices" / bdf / "device").write_text("0x401e\n")
    (galaxy / "devices").rename(galaxy / "off")
    (galaxy / "devices").mkdir()

    def rescan():
        (galaxy / "devices").rmdir()
        (galaxy / "off").rename(galaxy / "devices")

    monkeypatch.setattr(reset, "_rescan_pci", rescan)
    monkeypatch.setattr(reset.time, "sleep", lambda s: None)
    assert run_reset() == 0


def test_chips_back_at_other_addresses_are_not_missing(galaxy, monkeypatch):
    FakeDevice.ports[31] = 8, 2  # a cable port without a partner
    resets = []

    def ipmi_reset():
        resets.append(1)
        old = galaxy / "devices" / GALAXY_BDFS[31]
        if old.exists():
            shutil.rmtree(old)
            add_chip(galaxy, 31, "0000:c9:00.0")

    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", ipmi_reset)
    assert run_reset() == 0
    assert len(resets) == 1


@pytest.mark.parametrize(
    "port, states, code, resets_done",
    [
        # Port 5 goes to a chip in the box: must be up, else reset again
        (5, [0, 0, 1], 0, 1),
        (5, [0, 2], 1, 3),
        (5, [0, 3], 1, 3),
        # Port 8 goes to a cable: waited for while it trains, but down is no fault
        (8, [0, 0, 1], 0, 1),
        (8, [0, 2], 0, 1),
        (8, [0, 3], 0, 1),
        (8, [99, 1], 0, 1),
        (8, [0], 0, 1),
    ],
)
def test_waits_for_the_ethernet_links(
    galaxy, monkeypatch, capsys, port, states, code, resets_done
):
    resets = []
    clock = [0.0]

    def ipmi_reset():
        resets.append(1)
        coming = iter(states)
        FakeDevice.ports[9] = port, next(coming)

        def sleep(seconds):
            clock[0] += seconds
            FakeDevice.ports[9] = port, next(coming, states[-1])

        monkeypatch.setattr(reset.time, "sleep", sleep)

    monkeypatch.setattr(reset.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", ipmi_reset)
    assert run_reset() == code
    assert len(resets) == resets_done
    out = capsys.readouterr().out
    if states == [0]:  # a port without a partner is not waited for for long
        assert reset.GLX_CABLE_LINKS_TIMEOUT_S <= clock[0] < reset.GLX_LINKS_TIMEOUT_S
    fault = "chip 0000:42:00.0 (tray 2) has Ethernet port(s) ["
    assert (fault in out) == (code == 1)
    if port == 8:
        assert ("Cable ports down" in out) == (states[-1] in (0, 2))


def test_arc_that_starts_after_post_reset_is_set_up_again_without_a_tray_reset(
    fake_galaxy, monkeypatch
):
    galaxy, _ = fake_galaxy
    silent = beat_function(galaxy, ["0000:c3:00.0"])
    index = GALAXY_BDFS.index("0000:c3:00.0")
    monkeypatch.setattr(reset, "should_use_secondary_bus_reset", lambda g: True)
    flags = reset.IoctlResetFlags
    resets, again = [], []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))

    def ioctl(ids, flag):
        if ids == [index]:
            again.append(flag)
        return []

    monkeypatch.setattr(reset, "parallel_reset_device_ioctl", ioctl)
    monkeypatch.setattr(
        reset.time, "sleep", lambda s: flags.POST_RESET in again and silent()
    )
    assert run_reset() == 0
    assert len(resets) == 1
    assert again == [flags.USER_RESET, flags.RESET_PCIE_LINK, flags.POST_RESET]


@pytest.mark.parametrize("moves_again", (True, False))
def test_port_that_is_up_but_whose_firmware_stands_still_counts_as_down(
    galaxy, monkeypatch, capsys, moves_again
):
    monkeypatch.setattr(FakeDevice, "stuck", {7: 7})
    resets, waits = [], []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))
    if moves_again:
        monkeypatch.setattr(
            reset.time, "sleep", lambda s: waits.append(s) or FakeDevice.stuck.clear()
        )
    else:
        monkeypatch.setattr(reset, "GLX_LINKS_TIMEOUT_S", 0)
    assert run_reset() == int(not moves_again)
    assert len(resets) == (1 if moves_again else reset.GLX_RESET_TRIES)
    assert len(waits) == moves_again
    out = capsys.readouterr().out
    assert ("0000:08:00.0 (tray 1) has Ethernet port(s) [7] down" in out) != moves_again


def test_cable_port_whose_firmware_stands_still_is_only_named(
    galaxy, monkeypatch, capsys
):
    monkeypatch.setattr(FakeDevice, "stuck", {7: 8})
    monkeypatch.setattr(reset, "GLX_LINKS_TIMEOUT_S", 0)
    resets = []
    monkeypatch.setattr(reset, "run_galaxy_ipmi_reset", lambda: resets.append(1))
    assert run_reset() == 0
    assert len(resets) == 1
    assert "'0000:08:00.0': [8]" in capsys.readouterr().out

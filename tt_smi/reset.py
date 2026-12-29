# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Reset-related functions for tt-smi: PCI board reset, galaxy 6U tray reset, and helpers.

Device-selection parsing for ``-r`` / ``--reset`` lives in
:mod:`tt_smi.device_input`; this module focuses on the reset mechanism itself.
"""

import datetime
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

from tt_tools_common.ui_common.themes import CMD_LINE_COLOR
from tt_tools_common.reset_common.wh_reset import WHChipReset
from tt_tools_common.reset_common.bh_reset import BHChipReset
from tt_smi.utils import (
    discover,
    get_dev_id_from_bdf,
    get_driver_version,
    is_driver_version_at_least,
    IoctlResetFlags,
    reset_device_ioctl,
)
from tt_smi import constants
from tt_smi.constants import get_default_discovery_options
from tt_smi.device_input import SmiDeviceInput, SmiDeviceTargetKind
from pyluwen import (
    PciChip,
    pci_scan,
)
from tt_umd import (
    WarmReset,
    PCIDevice,
    TTDevice,
)
from tt_tools_common.utils_common.tools_utils import (
    detect_chips_with_callback,
)

MINIMUM_DRIVER_VERSION_GALAXY_SECONDARY_BUS_RESET = "2.7.0"
# BMC v0.05.22 adds op_mode 0x3: UBB reset without RST_RETIMER_PERST_N.
# op_mode 0x0 is the legacy command that also asserts RST_RETIMER_PERST_N.
MINIMUM_BMC_VERSION_NO_RETIMER_RESET = "0.05.22"
GLX_IPMI_OP_MODE_WITH_RETIMER = "0x0"
GLX_IPMI_OP_MODE_NO_RETIMER = "0x3"
GLX_EXPECTED_CHIPS = 32
GLX_EXIT_CHIPS_MISSING = 4
GLX_RESET_TRIES = 3
GLX_LINK_RESET_TRIES = 3
# Chips are back within seconds of the reset. A chip still missing after 15 s gets
# another reset; the last try waits longer before the reset is called failed.
GLX_RECOUNT_TIMEOUT_S = 15
GLX_LAST_RECOUNT_TIMEOUT_S = 120
GLX_WORMHOLE_WAIT_S = 30  # Wormhole firmware boots slower: up to 90 s on a Galaxy
GLX_RESCAN_TIMEOUT_S = 5
GLX_SYSFS_WRITE_TIMEOUT_S = 30  # the kernel can block such a write
GLX_LINK_SPEED_TIMEOUT_S = 2  # a link starts at 2.5 GT/s and then speeds up
# GT/s: some Blackhole Galaxies run their PCIe links at this on purpose, none slower
GLX_MIN_LINK_SPEED = 16
ALL_ONES = 0xFFFFFFFF  # what a read of a dead chip returns
TELEMETRY_HEARTBEAT = 32  # UMD's tag TIMER_HEARTBEAT
GLX_ARC_TIMEOUT_S = 3  # a running ARC moves its heartbeat about 10 times a second
# Links are up about 5 s after the chips; a port without a partner trains for 40-60 s,
# so cable ports get only 10 s more once the links inside the box are up.
GLX_LINKS_TIMEOUT_S = 60
GLX_CABLE_LINKS_TIMEOUT_S = 10
# The Ethernet cores a Blackhole Galaxy uses (translated NOC coordinates; 2 more per chip
# are not connected) and tt-umd's eth_status_t.port_status
ETH_CORES = [(x, 25) for x in range(20, 30)]
ETH_PORT_STATUS_ADDR = 0x7CC04
ETH_TRAINING, ETH_UP, ETH_FAILED = 0, 1, 2  # 3 = not connected
ETH_HEARTBEAT_ADDR = 0x7CC70  # its firmware counts this up, over 1000 times a second
# Ports of a Blackhole Galaxy tray that go to a cable connector, by ASIC (1-8, the last
# digit of the PCI bus). The other ports are wired to a chip in the same box.
# From UBB_BLACKHOLE in tt-metal's tools/scaleout/board/board.cpp.
GLX_CABLE_PORTS = {
    1: (0, 1, 2, 3, 8, 9),
    2: (0, 1, 8, 9),
    3: (0, 1, 8, 9),
    4: (0, 1, 8, 9),
    5: (2, 3, 8, 9),
    6: (8, 9),
    7: (8, 9),
    8: (8, 9),
}
GLX_ANY_CABLE_PORT = (0, 1, 2, 3, 8, 9)  # chip at an unexpected bus address
SYSFS_PCI = "/sys/bus/pci"
DEV_TENSTORRENT = "/dev/tenstorrent"
PROC_TENSTORRENT = "/proc/driver/tenstorrent"


def _ipmi_output_is_param_out_of_range(output: str) -> bool:
    text = output.lower()
    return "rsp=0xc9" in text or "parameter out of range" in text


def _galaxy_ipmi_cmd(
    ubb_num: str, dev_num: str, op_mode: str, reset_time: str
) -> List[str]:
    return [
        "sudo",
        "ipmitool",
        "raw",
        "0x30",
        "0x8B",
        ubb_num,
        dev_num,
        op_mode,
        reset_time,
    ]


def _run_ipmitool(cmd: List[str]) -> subprocess.CompletedProcess:
    print(f"Executing command: {' '.join(cmd)}")
    try:
        return subprocess.run(cmd, capture_output=True, text=True)
    except FileNotFoundError as e:
        raise RuntimeError(
            "Failed to execute ipmitool. Ensure ipmitool is installed and sudo is available."
        ) from e


def _ipmi_failure_detail(result: subprocess.CompletedProcess) -> str:
    if result.returncode == 0:
        return ""
    return f"{result.stdout}{result.stderr}".strip() or f"exit code {result.returncode}"


def run_galaxy_ipmi_reset(
    ubb_num: str = "0xF",
    dev_num: str = "0xFF",
    op_mode: str = GLX_IPMI_OP_MODE_NO_RETIMER,
    reset_time: str = "0xF",
) -> None:
    """
    Issue the Galaxy UBB IPMI reset, preferring no-retimer op_mode 0x3.

    BMC firmware v0.05.22 or later accepts 0x3. Older BMCs reject it with
    IPMI completion code 0xc9 (Parameter out of range) and do not reset.
    On any 0x3 failure, print a warning and fall back to legacy op_mode 0x0
    so the tray reset still goes through.
    """
    result = _run_ipmitool(
        _galaxy_ipmi_cmd(ubb_num, dev_num, op_mode, reset_time)
    )
    failure = _ipmi_failure_detail(result)
    if not failure:
        return

    # Already on the legacy command (or a caller overrode op_mode): do not recurse.
    if op_mode == GLX_IPMI_OP_MODE_WITH_RETIMER:
        raise RuntimeError(f"IPMI command failed: {failure}")

    if _ipmi_output_is_param_out_of_range(failure):
        print(
            f"{CMD_LINE_COLOR.YELLOW}WARNING! "
            f"This Galaxy is on BMC < v{MINIMUM_BMC_VERSION_NO_RETIMER_RESET}, "
            "so reset without PCIe retimer (op_mode 0x3) is not supported. "
            f"Upgrade BMC firmware to v{MINIMUM_BMC_VERSION_NO_RETIMER_RESET} or later to enable it.{CMD_LINE_COLOR.ENDC}\n"
            f"{CMD_LINE_COLOR.BLUE}Falling back to legacy retimer reset (op_mode {GLX_IPMI_OP_MODE_WITH_RETIMER})...{CMD_LINE_COLOR.ENDC}"
        )
    else:
        print(
            f"{CMD_LINE_COLOR.YELLOW}WARNING!{CMD_LINE_COLOR.ENDC} "
            f"Galaxy no-retimer IPMI reset (op_mode {GLX_IPMI_OP_MODE_NO_RETIMER}) failed:\n"
            f"{failure}\n"
            f"{CMD_LINE_COLOR.BLUE}Falling back to legacy retimer reset (op_mode {GLX_IPMI_OP_MODE_WITH_RETIMER})...{CMD_LINE_COLOR.ENDC}"
        )

    fallback = _run_ipmitool(
        _galaxy_ipmi_cmd(
            ubb_num, dev_num, GLX_IPMI_OP_MODE_WITH_RETIMER, reset_time
        )
    )
    fallback_failure = _ipmi_failure_detail(fallback)
    if fallback_failure:
        raise RuntimeError(f"IPMI command failed: {fallback_failure}")


def should_use_secondary_bus_reset(is_galaxy: bool) -> bool:
    """
    Whether to issue secondary bus reset (RESET_PCIE_LINK IOCTL) before ASIC reset.

    Non-Galaxy systems always use secondary bus reset. Galaxy systems use it only
    when KMD is >= 2.7.0.
    """
    if not is_galaxy:
        return True
    driver_version = get_driver_version()
    if driver_version is None:
        return False
    return is_driver_version_at_least(
        driver_version, MINIMUM_DRIVER_VERSION_GALAXY_SECONDARY_BUS_RESET
    )


def parallel_reset_device_ioctl(device_ids: List[int], flag: int) -> List[int]:
    """
    Issue reset ioctl on each device in parallel.

    Returns interface IDs where the ioctl did not complete successfully.
    """
    if not device_ids:
        return []

    def ioctl_one(interface_id: int) -> tuple[int, bool]:
        try:
            return interface_id, reset_device_ioctl(interface_id, flag)
        except OSError:  # the chip dropped off the bus
            return interface_id, False

    failed: List[int] = []
    with ThreadPoolExecutor(max_workers=len(device_ids)) as pool:
        for interface_id, ok in pool.map(ioctl_one, device_ids):
            if not ok:
                failed.append(interface_id)
    return failed


# Keep this function for now, but it's not used anywhere in the codebase.
# It is the check that is used in Funtest for Galaxy systems and we might need to reference it later.
def check_wh_galaxy_eth_link_status(devices):
    """
    Check the WH Galaxy Ethernet link status.
    Returns True if the link is up, False otherwise.
    """
    noc_id = 0
    DEBUG_BUF_ADDR = 0x12c0  # For eth fw 5.0.0 and above
    eth_locations_noc_0 = [
        (9, 0), (1, 0), (8, 0), (2, 0), (7, 0), (3, 0), (6, 0), (4, 0),
        (9, 6), (1, 6), (8, 6), (2, 6), (7, 6), (3, 6), (6, 6), (4, 6),
    ]
    LINK_INACTIVE_FAIL_DUMMY_PACKET = 10
    if len(devices) != 32:
        print(
            CMD_LINE_COLOR.RED,
            f"Error: Expected 32 devices for WH Galaxy Ethernet link status check, seeing {len(devices)}, please try reset again or cold boot the system.",
            CMD_LINE_COLOR.ENDC,
        )
        sys.exit(1)

    link_errors = {}
    for i, device in enumerate(devices):
        for eth in range(16):
            eth_x, eth_y = eth_locations_noc_0[eth]
            link_error = device.noc_read32(noc_id, eth_x, eth_y, DEBUG_BUF_ADDR + 0x4 * 96)
            if link_error == LINK_INACTIVE_FAIL_DUMMY_PACKET:
                link_errors[i] = eth

    if link_errors:
        for board_idx, eth in link_errors.items():
            print(
                CMD_LINE_COLOR.RED,
                f"Board {board_idx} has link error on eth port {eth}",
                CMD_LINE_COLOR.ENDC,
            )
        raise Exception("WH Galaxy Ethernet link errors detected!")

def umd_pci_warm_reset(
    reset_input: SmiDeviceInput,
):
    """
    Reset the PCI devices using UMD warm reset.
    """
    chips = PCIDevice.enumerate_devices_info()
    # check if any of the chips are galaxy
    is_galaxy = False
    for info in chips.values():
        if info.subsystem_id in {0x35, 0x47, 0x202}:
            is_galaxy = True
            break
    if is_galaxy:
        print(
            CMD_LINE_COLOR.YELLOW,
            "CPLD FW v1.16 or higher is required to use tt-smi -r on Galaxy systems.",
            "If tt-smi -r fails, please continue to use tt-smi -glx_reset instead and contact your system administrator to request a CPLD update.",
            CMD_LINE_COLOR.ENDC,
        )
    secondary_bus_reset = should_use_secondary_bus_reset(is_galaxy)

    reset_indices = reset_input.value
    if reset_input.type == SmiDeviceTargetKind.ALL:
        reset_indices = list(chips.keys())
        print(f"Resetting all PCI devices: {reset_indices}")
        WarmReset.warm_reset(reset_indices, secondary_bus_reset=secondary_bus_reset)
        return
    if reset_input.type == SmiDeviceTargetKind.UMD_LOGICAL_ID:
        print(f"Resetting UMD logical IDs: {reset_input.value}")
        WarmReset.warm_reset_chip_id(reset_indices, secondary_bus_reset=secondary_bus_reset)
        return
    if reset_input.type == SmiDeviceTargetKind.PCI_BDF:
        print(f"Resetting PCI BDFs: {reset_input.value}")
        WarmReset.warm_reset_pci_bdfs(reset_indices, secondary_bus_reset=secondary_bus_reset)
        return
    if reset_input.type == SmiDeviceTargetKind.DEV_TENSTORRENT_ID:
        print(f"Resetting /dev/tenstorrent IDs: {reset_input.value}")
        WarmReset.warm_reset(reset_indices, secondary_bus_reset=secondary_bus_reset)
        return
    raise ValueError(f"Invalid reset type: {reset_input.type}")

def luwen_pci_reset(
    reset_input: SmiDeviceInput,
):
    """
    Reset the PCI devices using luwen (pyluwen): discover board type per device
    and call WHChipReset or BHChipReset as appropriate.
    """
    if reset_input.type == SmiDeviceTargetKind.ALL:
        reset_indices = pci_scan()
    elif reset_input.type == SmiDeviceTargetKind.UMD_LOGICAL_ID:
        print(
            CMD_LINE_COLOR.RED,
            "UMD ID reset not supported for luwen. Please use tt-smi -r /dev/tenstorrent/<id> or tt-smi -r <PCI BDF> instead.",
            CMD_LINE_COLOR.ENDC,
        )
        sys.exit(1)
    elif reset_input.type == SmiDeviceTargetKind.PCI_BDF:
        print(f"Resetting PCI BDFs: {reset_input.value}")
        reset_indices = [get_dev_id_from_bdf(bdf) for bdf in reset_input.value]
    elif reset_input.type == SmiDeviceTargetKind.DEV_TENSTORRENT_ID:
        print(f"Resetting /dev/tenstorrent IDs: {reset_input.value}")
        reset_indices = list(reset_input.value)
    else:
        raise ValueError(f"Invalid reset type: {reset_input.type}")

    reset_wh_pci_idx: List[int] = []
    reset_bh_pci_idx: List[int] = []
    board_types = set()
    for pci_idx in reset_indices:
        try:
            chip = PciChip(pci_interface=pci_idx)
        except Exception as e:
            print(e, file=sys.stderr)
            print(
                CMD_LINE_COLOR.RED,
                f"Error accessing board at PCI index {pci_idx}! Use -ls to see all devices available to reset",
                CMD_LINE_COLOR.ENDC,
            )
            continue
        try:
            if chip.as_wh():
                reset_wh_pci_idx.append(pci_idx)
                board_types.add(chip.as_wh().pci_board_type())
            elif chip.as_bh():
                reset_bh_pci_idx.append(pci_idx)
                board_types.add(chip.as_bh().pci_board_type())
            else:
                print(
                    CMD_LINE_COLOR.RED,
                    "Unknown chip type detected. Exiting...",
                    CMD_LINE_COLOR.ENDC,
                )
                sys.exit(1)
        finally:
            del chip

    is_galaxy = board_types <= {0x35, 0x47, 0x202}
    if is_galaxy:
        print(
            CMD_LINE_COLOR.YELLOW,
            "CPLD FW v1.16 or higher is required to use tt-smi -r on Galaxy systems.",
            "If tt-smi -r fails, please continue to use tt-smi -glx_reset instead and contact your system administrator to request a CPLD update.",
            CMD_LINE_COLOR.ENDC,
        )

    secondary_bus_reset = should_use_secondary_bus_reset(is_galaxy)
    if reset_wh_pci_idx:
        WHChipReset().full_lds_reset(
            pci_interfaces=reset_wh_pci_idx, secondary_bus_reset=secondary_bus_reset
        )
    if reset_bh_pci_idx:
        BHChipReset().full_lds_reset(
            pci_interfaces=reset_bh_pci_idx, secondary_bus_reset=secondary_bus_reset
        )


def pci_board_reset(
    reset_input: SmiDeviceInput,
    reinit: bool = False,
    print_status: bool = True,
    use_umd: bool = False,
    eth_train_skip: bool = False,
):
    """Given a ``SmiDeviceInput`` ``reset_input``, reset the PCI devices using UMD warm reset or luwen (pyluwen)."""

    if use_umd:
        umd_pci_warm_reset(reset_input)
    else:
        luwen_pci_reset(reset_input)

    if reinit:
        print(
            CMD_LINE_COLOR.PURPLE,
            "Re-initializing boards after reset....",
            CMD_LINE_COLOR.ENDC,
        )
        try:
            if use_umd:
                options = get_default_discovery_options()
                if eth_train_skip:
                    options.discover_remote_devices = False
                    options.wait_on_ethernet_link_training = False
                discover(options)
            else:
                os.environ["RUST_BACKTRACE"] = "full"
                detect_chips_with_callback(print_status=print_status, ignore_ethernet=eth_train_skip)
        except Exception as e:
            print(
                CMD_LINE_COLOR.RED,
                f"Error when re-initializing chips!\n {e}",
                CMD_LINE_COLOR.ENDC,
            )
            sys.exit(1)


def _glx_chips() -> tuple:
    """Tenstorrent chips in sysfs: ({BDF: PCI device id} of every chip listed,
    {BDF: /dev/tenstorrent index} of the chips that are back). A chip is back when its
    config space answers (not all ones), the driver is bound, it has a device node and
    PCI_COMMAND bit 6 is clear: tt-kmd's USER_RESET sets that bit as the reset marker
    and POST_RESET fails while it is still set."""
    known, present = {}, {}
    for path in glob.glob(os.path.join(SYSFS_PCI, "devices", "*")):
        bdf = os.path.basename(path)
        try:
            with open(os.path.join(path, "vendor")) as f:
                if f.read().strip() != "0x1e52":
                    continue
            with open(os.path.join(path, "device")) as f:
                known[bdf] = f.read().strip()
            with open(os.path.join(path, "config"), "rb") as f:
                config = f.read(6)
            if (
                config[:2] != b"\x52\x1e"
                or int.from_bytes(config[4:6], "little") & 0x40
            ):
                continue
            driver = os.readlink(os.path.join(path, "driver"))
            nodes = glob.glob(os.path.join(path, "tenstorrent", "tenstorrent!*"))
            if os.path.basename(driver) == "tenstorrent" and nodes:
                index = int(os.path.basename(nodes[0]).split("!")[1])
                # udev creates the device file a moment after the sysfs entry
                node = os.path.join(DEV_TENSTORRENT, str(index))
                if os.access(node, os.R_OK | os.W_OK):
                    present[bdf] = index
        except (OSError, ValueError):
            continue
    return known, present


def _wait_for_glx_chips(timeout_s: int) -> tuple:
    """Recount every second until GLX_EXPECTED_CHIPS are back, or timeout_s passes.
    Returns what _glx_chips returns."""
    deadline = time.monotonic() + timeout_s
    shown = None
    while True:
        known, present = _glx_chips()
        if len(present) != shown:
            shown = len(present)
            print(f"Recount after reset: {shown}/{GLX_EXPECTED_CHIPS} chips present")
        if shown >= GLX_EXPECTED_CHIPS or time.monotonic() >= deadline:
            return known, present
        time.sleep(1)


def _glx_links_down() -> List[int]:
    """/dev/tenstorrent index of each chip whose config space reads all ones: the driver
    still holds it, but its PCIe link is down."""
    down = []
    for node in glob.glob(
        os.path.join(SYSFS_PCI, "devices", "*", "tenstorrent", "tenstorrent!*")
    ):
        try:
            with open(os.path.join(node, "..", "..", "config"), "rb") as f:
                if f.read(2) == b"\xff\xff":
                    down.append(int(node.rsplit("!", 1)[1]))
        except OSError:  # the driver let go of the chip meanwhile
            continue
    return down


def _glx_slow_links(present: dict) -> dict:
    """{BDF: fault} of the chips whose PCIe link came back below GLX_MIN_LINK_SPEED or
    with lanes missing. Reads the port above the chip, not the chip."""

    def port_value(bdf, name):
        chip = os.path.realpath(os.path.join(SYSFS_PCI, "devices", bdf))
        with open(os.path.join(os.path.dirname(chip), name)) as f:
            return float(f.read().split()[0])

    deadline = time.monotonic() + GLX_LINK_SPEED_TIMEOUT_S
    while True:
        slow = {}
        for bdf in present:
            try:
                speed = port_value(bdf, "current_link_speed")
                width = port_value(bdf, "current_link_width")
                if speed < GLX_MIN_LINK_SPEED or width < port_value(
                    bdf, "max_link_width"
                ):
                    slow[bdf] = f"has a slow PCIe link ({speed} GT/s x{width:.0f})"
            except (OSError, ValueError):  # no port above the chip, or "Unknown"
                continue
        if not slow or time.monotonic() >= deadline:
            return slow
        time.sleep(0.1)


def _glx_not_restored(present: dict) -> List[str]:
    """BDFs of the chips that must not be read: off the bus again, or with memory space
    off (PCI_COMMAND bit 1). POST_RESET does not turn that on for a chip that did not
    take USER_RESET."""
    off = []
    for bdf in present:
        try:
            with open(os.path.join(SYSFS_PCI, "devices", bdf, "config"), "rb") as f:
                config = f.read(6)
            if config[:2] != b"\x52\x1e" or not config[4] & 2:
                off.append(bdf)
        except (OSError, IndexError):
            off.append(bdf)
    return off


def _glx_silent_arcs(present: dict) -> tuple:
    """(BDFs of the chips whose ARC does not answer: its heartbeat cannot be read or stands
    still, those of them that must not be read again). The heartbeat comes from tt-kmd's
    tt_heartbeat, or from UMD for a chip without that file: an older tt-kmd, or the ARC hung
    while the driver was loading. A chip that reads all ones, or that UMD gives up on (hung
    PCIe link or NOC, or no ARC), is not read again: that could crash the host."""
    dead = set()

    def heartbeat(bdf):
        if bdf in dead:
            return "unreadable"
        path = f"{SYSFS_PCI}/devices/{bdf}/tenstorrent/tenstorrent!{present[bdf]}/tt_heartbeat"
        try:
            if os.path.exists(path):
                with open(path) as f:
                    value = f.read().strip()
            else:
                device = TTDevice.create(present[bdf])
                device.init_tt_device(datetime.timedelta(seconds=GLX_ARC_TIMEOUT_S))
                telemetry = device.get_arc_telemetry_reader()
                value = str(telemetry.read_entry(TELEMETRY_HEARTBEAT))
        except OSError:  # tt-kmd found no ARC, or not yet
            return "unreadable"
        except Exception:  # from UMD
            value = str(ALL_ONES)
        if value == str(ALL_ONES):
            dead.add(bdf)
            return "unreadable"
        return value

    first = {bdf: heartbeat(bdf) for bdf in present}
    silent = list(present)
    deadline = time.monotonic() + GLX_ARC_TIMEOUT_S
    while True:
        silent = [b for b in silent if heartbeat(b) in (first[b], "unreadable")]
        if not silent or time.monotonic() >= deadline:
            return sorted(silent), dead
        time.sleep(0.1)


def _glx_eth_ports(present: dict, beats: dict) -> tuple:
    """({(BDF, port): port status} of the Ethernet ports (Blackhole), None), or as soon as
    a chip fails or reads all ones: (the ports so far, BDF of that chip). A port that says
    it is up counts as training until its heartbeat has moved from the one in beats, where
    the first call puts it: the firmware can stand still, for seconds or for good."""
    ports = {}
    for bdf, index in present.items():
        try:
            device = TTDevice.create(index)
            for port, (x, y) in enumerate(ETH_CORES):
                status = device.noc_read32(x, y, ETH_PORT_STATUS_ADDR)
                beat = device.noc_read32(x, y, ETH_HEARTBEAT_ADDR)
                if ALL_ONES in (status, beat):
                    return ports, bdf
                if beats.setdefault((bdf, port), beat) == beat and status == ETH_UP:
                    status = ETH_TRAINING
                if status <= 3:
                    ports[bdf, port] = status
        except Exception:
            return ports, bdf
    return ports, None


def _wait_for_glx_links(present: dict) -> dict:
    """Wait until every port to a chip in this box is up, and up to
    GLX_CABLE_LINKS_TIMEOUT_S more until no cable port is training.
    Returns {BDF: fault} of the chips with in-box ports still down, or at once of the
    first chip that stops answering: reading a hung chip can crash the host. For the same
    reason it is not known which cable ports were up before the reset; one that is down
    is no failure: it may have no partner.
    """
    print("Waiting for the Ethernet links...")
    deadline = time.monotonic() + GLX_LINKS_TIMEOUT_S
    in_box_up, beats = False, {}
    while True:
        first = not beats
        now, lost = _glx_eth_ports(present, beats)
        if lost:
            return {lost: "stopped answering"}
        if first:  # a second look shows which heartbeats move
            continue
        in_box, cables, training = {}, {}, False
        for bdf in sorted(present):
            cable_ports = GLX_CABLE_PORTS.get(
                int(bdf.split(":")[1], 16) & 0xF, GLX_ANY_CABLE_PORT
            )
            for port in range(len(ETH_CORES)):
                status = now.get((bdf, port), ETH_TRAINING)
                if port not in cable_ports:
                    if status != ETH_UP:
                        in_box.setdefault(bdf, []).append(port)
                elif status in (ETH_TRAINING, ETH_FAILED):
                    cables.setdefault(bdf, []).append(port)
                    training = training or status == ETH_TRAINING
        if not (in_box or in_box_up):
            in_box_up = True
            deadline = min(deadline, time.monotonic() + GLX_CABLE_LINKS_TIMEOUT_S)
        if not (in_box or training) or time.monotonic() >= deadline:
            print(f"Ethernet ports up: {list(now.values()).count(ETH_UP)}")
            if cables:
                print(f"Cable ports down (no partner, or a cable to check): {cables}")
            return {
                b: f"has Ethernet port(s) {p} down (or their firmware stands still)"
                for b, p in in_box.items()
            }
        time.sleep(0.5)


def _write_sysfs_pci(path: str, value: str) -> str:
    """Write a file under /sys/bus/pci as root. Returns the fault, "" if there is none."""
    # Not subprocess.run: after its timeout it waits for the process, and one stuck in
    # the kernel cannot be killed
    tee = subprocess.Popen(
        ["sudo", "-n", "tee", f"{SYSFS_PCI}/{path}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        tee.communicate(value, timeout=GLX_SYSFS_WRITE_TIMEOUT_S)
        return "failed (is sudo tee allowed?)" if tee.returncode else ""
    except subprocess.TimeoutExpired:
        return f"not done after {GLX_SYSFS_WRITE_TIMEOUT_S} s"


def _rescan_pci() -> None:
    """Let the kernel look for chips that are off the bus: a reset alone does not add them back."""
    fault = _write_sysfs_pci("rescan", "1")
    if fault:
        print(
            CMD_LINE_COLOR.YELLOW,
            f"Warning: PCI rescan {fault}. Continuing...",
            CMD_LINE_COLOR.ENDC,
        )


def _glx_odd_iommu_types() -> tuple:
    """(the DMA type that the host set on its chips or "", the chips with another IOMMU
    type). A chip that a rescan adds back has the kernel's default type instead, and
    workloads cannot run on the mix."""
    types = {}
    for bdf in sorted(_glx_chips()[0]):
        try:
            with open(f"{SYSFS_PCI}/devices/{bdf}/iommu_group/type") as f:
                types[bdf] = f.read().strip()
        except OSError:
            types[bdf] = ""
    dma_types = [t for t in types.values() if t.startswith("DMA")]
    wanted = max(dma_types, key=dma_types.count, default="")
    return wanted, [bdf for bdf in types if wanted and types[bdf] != wanted]


def _set_glx_iommu_type(bdf: str, index: int, iommu_type: str) -> bool:
    """False when the kernel blocks a write: the next chip can then block too."""
    print(f"Changing the IOMMU type of chip {bdf} back to {iommu_type}...")
    fault, users_path = "", os.path.join(PROC_TENSTORRENT, str(index), "pids")
    try:
        with open(users_path) as f:
            users = f.read().split()
        if users:
            fault = f"not done: process {', '.join(users)} has the chip open"
    except OSError:
        fault = f"not done: cannot read {users_path}"
    if not fault:
        # The kernel changes the type only while no driver holds the chip
        try:
            fault = _write_sysfs_pci("drivers/tenstorrent/unbind", bdf)
            fault = fault or _write_sysfs_pci(
                f"devices/{bdf}/iommu_group/type", iommu_type
            )
        finally:
            bind_fault = _write_sysfs_pci("drivers/tenstorrent/bind", bdf)
            fault = ", ".join(filter(None, [fault, bind_fault]))
    if fault:
        print(
            CMD_LINE_COLOR.YELLOW,
            f"Warning: IOMMU type change {fault}. Continuing...",
            CMD_LINE_COLOR.ENDC,
        )
    return "not done after" not in fault


def _glx_reset_once(known_before: dict, never_lost: set, timeout_s: int) -> int:
    """One Galaxy reset, steps 1-6 of glx_6u_trays_reset. Returns the exit code: 0 when all
    chips are back at full PCIe speed, took POST_RESET, their ARCs answer and their links
    are up. Names the chips at fault. Takes the chips that are off the PCIe bus out of
    never_lost."""
    # Not from UMD: with TT_VISIBLE_DEVICES set it leaves chips out, but all are reset
    nodes = glob.glob(f"{DEV_TENSTORRENT}/[0-9]*")
    device_ids = sorted(int(os.path.basename(node)) for node in nodes)

    link_reset = should_use_secondary_bus_reset(True)
    if link_reset:
        print(
            CMD_LINE_COLOR.BLUE,
            f"Issuing RESET_PCIE_LINK on {len(device_ids)} devices before IPMI reset...",
            CMD_LINE_COLOR.ENDC,
        )
        for interface_id in parallel_reset_device_ioctl(
            device_ids, IoctlResetFlags.RESET_PCIE_LINK
        ):
            print(
                CMD_LINE_COLOR.YELLOW,
                f"Warning: Secondary bus reset not completed for device /dev/tenstorrent/{interface_id}. Continuing...",
                CMD_LINE_COLOR.ENDC,
            )

    print(
        CMD_LINE_COLOR.BLUE,
        f"Issuing USER_RESET on {len(device_ids)} devices before IPMI reset...",
        CMD_LINE_COLOR.ENDC,
    )
    for interface_id in parallel_reset_device_ioctl(
        device_ids, IoctlResetFlags.USER_RESET
    ):
        print(
            CMD_LINE_COLOR.YELLOW,
            f"Warning: USER_RESET did not complete for device /dev/tenstorrent/{interface_id}. Continuing...",
            CMD_LINE_COLOR.ENDC,
        )

    # IPMI reset without PCIe retimer (BMC v0.05.22+). Do not fall back to
    # op_mode 0x0 — that asserts RST_RETIMER_PERST_N and can drop NVMe.
    run_galaxy_ipmi_reset()
    wormhole = "0x401e" in {**known_before, **_glx_chips()[0]}.values()
    if wormhole:
        time.sleep(GLX_WORMHOLE_WAIT_S)
        timeout_s = GLX_LAST_RECOUNT_TIMEOUT_S
    known, present = _wait_for_glx_chips(timeout_s)
    for _ in range(GLX_LINK_RESET_TRIES if link_reset else 0):
        # A weak link can miss one link reset and come back with a later one
        slow = {} if wormhole else _glx_slow_links(present)
        bad_links = _glx_links_down() + [present[bdf] for bdf in slow]
        if not bad_links:
            break
        print(f"Resetting the PCIe link of {len(bad_links)} chip(s), down or slow...")
        parallel_reset_device_ioctl(bad_links, IoctlResetFlags.RESET_PCIE_LINK)
        known, present = _wait_for_glx_chips(GLX_RESCAN_TIMEOUT_S)
    if len(known) < GLX_EXPECTED_CHIPS:
        # Not before the reset: that could bring back a hung chip and crash the host
        print("Chips are off the PCIe bus, rescanning it...")
        never_lost.intersection_update(known)
        _rescan_pci()
        known, present = _wait_for_glx_chips(GLX_RESCAN_TIMEOUT_S)
    # Now, because nothing has opened the added chips yet. In every try: a chip can take
    # longer to come back than the wait after the rescan
    iommu_type, odd = _glx_odd_iommu_types()
    added = [bdf for bdf in odd if bdf in present and bdf not in never_lost]
    for bdf in added:
        if not _set_glx_iommu_type(bdf, present[bdf], iommu_type):
            never_lost.update(added)  # leave them alone in the next tries too
            break
    if added:
        known, present = _wait_for_glx_chips(GLX_RESCAN_TIMEOUT_S)
    wormhole = wormhole or "0x401e" in known.values()

    # Issue POST_RESET ioctl on the devices that came back
    print(
        CMD_LINE_COLOR.BLUE,
        f"Issuing POST_RESET on {len(present)} devices after IPMI reset...",
        CMD_LINE_COLOR.ENDC,
    )
    post_reset_failed = parallel_reset_device_ioctl(
        sorted(present.values()), IoctlResetFlags.POST_RESET
    )
    faults = {}
    if not wormhole:

        def silent_arcs(chips):
            off = _glx_not_restored(chips)
            faults.update(dict.fromkeys(off, "was not set up again by the driver"))
            skip = [*off, *(b for b in chips if chips[b] in post_reset_failed)]
            return _glx_silent_arcs({b: chips[b] for b in chips if b not in skip})

        silent, dead = silent_arcs(present)
        again = {bdf: present[bdf] for bdf in silent if bdf not in dead}
        if again and link_reset:
            # POST_RESET can come before a chip's ARC runs. tt-kmd then leaves the chip half
            # set up; only a new USER_RESET, link reset and POST_RESET set it up again.
            print(f"The ARC of {len(again)} chip(s) does not answer, trying again...")
            ids = list(again.values())
            parallel_reset_device_ioctl(ids, IoctlResetFlags.USER_RESET)
            parallel_reset_device_ioctl(ids, IoctlResetFlags.RESET_PCIE_LINK)
            post_reset_failed += parallel_reset_device_ioctl(
                ids, IoctlResetFlags.POST_RESET
            )
            silent = [*dead, *silent_arcs(again)[0]]
        faults.update(dict.fromkeys(silent, "ARC does not answer"))
        faults.update(_glx_slow_links(present))
    for interface_id in post_reset_failed:
        print(
            CMD_LINE_COLOR.RED,
            f"Error: POST_RESET failed for device /dev/tenstorrent/{interface_id}.",
            CMD_LINE_COLOR.ENDC,
        )

    ubb_bus_ids = constants.WH_UBB_BUS_IDS if wormhole else constants.BH_UBB_BUS_IDS
    if len(present) < GLX_EXPECTED_CHIPS:
        known.update(known_before)
        if not wormhole:
            # A chip already off the bus before the reset is in neither list: derive
            # it from the tray layout, 8 chips per tray at bus base + 1..8. Blackhole
            # only: the Wormhole Galaxy's chip addresses are not assumed.
            domain = next(iter(known), "0000:").split(":")[0]
            for base in ubb_bus_ids.values():
                for i in range(1, 9):
                    known.setdefault(f"{domain}:{base + i:02x}:00.0", "")
        for bdf in sorted(set(known) - set(present)):
            faults[bdf] = "did not come back (or kept its reset marker)"
    elif not (wormhole or faults or post_reset_failed):
        faults = _wait_for_glx_links(present)
    for bdf, fault in faults.items():
        tray_bus = int(bdf.split(":")[1], 16) & 0xF0
        tray = next((t for t, base in ubb_bus_ids.items() if base == tray_bus), "?")
        print(
            CMD_LINE_COLOR.RED,
            f"Error: chip {bdf} (tray {tray}) {fault} after reset.",
            CMD_LINE_COLOR.ENDC,
        )
    if len(present) < GLX_EXPECTED_CHIPS:
        print(
            CMD_LINE_COLOR.RED,
            f"Only {len(present)}/{GLX_EXPECTED_CHIPS} chips back.",
            CMD_LINE_COLOR.ENDC,
        )
        return GLX_EXIT_CHIPS_MISSING
    return int(bool(post_reset_failed or faults))


def glx_6u_trays_reset(
    reinit: bool = True,
    ubb_num: str = "0xF",
    dev_num: str = "0xFF",
    op_mode: str = GLX_IPMI_OP_MODE_NO_RETIMER,
    reset_time: str = "0xF",
    print_status: bool = True,
    use_umd: bool = False,
    tries: int = GLX_RESET_TRIES,
):
    """
    Reset the ASICs on the galaxy systems with the following steps:
    1. Perform RESET_PCIE_LINK (tt-kmd 2.7.0 on) and USER_RESET ioctls on
       all chips. Nothing before the reset reads a chip's registers or rescans the
       bus: a hung chip could crash the host
    2. Reset the trays with IPMI (op_mode 0x3, no PCIe retimer)
    3. Recount every second until all 32 chips are back
       (config answers, driver bound, reset marker cleared), then reset the PCIe link of
       chips that do not answer or came back with a slow link, and rescan the bus if
       chips are off it. Give the chips added back the IOMMU type of the others
    4. Perform POST_RESET ioctl on the chips that are back
    5. Check that every chip's ARC heartbeat moves (a chip whose ARC does not answer gets
       one more USER_RESET, link reset and POST_RESET), and its PCIe speed and width
    6. Wait up to GLX_LINKS_TIMEOUT_S until every Ethernet link inside the box is up,
       then up to GLX_CABLE_LINKS_TIMEOUT_S for the cable ports still training
       (Wormhole: wait 30 s before step 3, skip the slow links and steps 5 and 6)
    7. If anything failed, start again, up to `tries` times
    8. Check that all chips have the same IOMMU type
    9. Reinit all chips
    Exits GLX_EXIT_CHIPS_MISSING (4) naming each chip not back, by BDF and tray, when
    the last try still left one missing.

    Args:
        reinit: Whether to reinitialize the chips after reset.
        ubb_num: The UBB number to reset. 0x0~0xF (bit map)
        dev_num: The device number to reset. 0x0~0xFF(bit map)
        op_mode: IPMI operation mode. 0x3 = reset without PCIe retimer (BMC v0.05.22+).
        reset_time: The reset time to use. resolution 10ms (ex. 0xF => 15 => 150ms)
        print_status: Whether to print out animations while detecting chips.
        use_umd: Whether to enumerate/reinit with UMD or pyluwen.
        tries: How often to reset at most.
    """
    # First, check if we're trying to do anything other than a full reset
    if (
        ubb_num != "0xF"
        or dev_num != "0xFF"
        or op_mode != GLX_IPMI_OP_MODE_NO_RETIMER
        or reset_time != "0xF"
    ):
        print(
            CMD_LINE_COLOR.RED,
            "Error: Galaxy 6U IPMI reset only supports full Galaxy reset ",
            f"(ubb_num=0xF, dev_num=0xFF, op_mode={GLX_IPMI_OP_MODE_NO_RETIMER}, reset_time=0xF)",
            CMD_LINE_COLOR.ENDC,
        )
        sys.exit(1)
    print(
        CMD_LINE_COLOR.PURPLE,
        "Resetting WH Galaxy trays with reset command...",
        CMD_LINE_COLOR.ENDC,
    )

    known_before, _ = _glx_chips()
    never_lost = set(known_before)
    for attempt in range(1, tries + 1):
        last = attempt == tries
        code = _glx_reset_once(
            known_before,
            never_lost,
            GLX_LAST_RECOUNT_TIMEOUT_S if last else GLX_RECOUNT_TIMEOUT_S,
        )
        if code == 0:
            break
        if last:
            sys.exit(code)
        print(
            CMD_LINE_COLOR.YELLOW,
            f"Resetting again (try {attempt + 1} of {tries})...",
            CMD_LINE_COLOR.ENDC,
        )
    iommu_type, odd = _glx_odd_iommu_types()
    for bdf in odd:
        print(
            CMD_LINE_COLOR.RED,
            f"Error: chip {bdf} does not have the IOMMU type {iommu_type} of the others: workloads can fail. Reboot the host.",
            CMD_LINE_COLOR.ENDC,
        )
    if odd:
        sys.exit(1)

    print(
        CMD_LINE_COLOR.PURPLE,
        "Re-initializing boards after reset....",
        CMD_LINE_COLOR.ENDC,
    )
    if not reinit:
        print(
            CMD_LINE_COLOR.GREEN,
            "Exiting after galaxy reset without re-initializing chips.",
            CMD_LINE_COLOR.ENDC,
        )
        sys.exit(0)
    try:
        if use_umd:
            options = get_default_discovery_options()
            options.discover_remote_devices = False
            options.wait_on_ethernet_link_training = False
            _, devices = discover(options)
            chip_count = len(devices)
        else:
            os.environ["RUST_BACKTRACE"] = "full"
            chips = detect_chips_with_callback(
                local_only=True, ignore_ethernet=True, print_status=print_status
            )
            chip_count = len(chips)
    except Exception as e:
        print(
            CMD_LINE_COLOR.RED,
            f"Error when re-initializing chips!\n {e}",
            CMD_LINE_COLOR.ENDC,
        )
        sys.exit(1)

    print(
        CMD_LINE_COLOR.GREEN,
        f"Re-initialized {chip_count} boards after reset. Exiting...",
        CMD_LINE_COLOR.ENDC,
    )
    sys.exit(0)

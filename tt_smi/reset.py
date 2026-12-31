# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Reset-related functions for tt-smi: PCI board reset, galaxy 6U tray reset, and helpers.

Device-selection parsing for ``-r`` / ``--reset`` lives in
:mod:`tt_smi.device_input`; this module focuses on the reset mechanism itself.
"""

import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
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
from tt_smi.constants import BH_UBB_BUS_IDS, get_default_discovery_options
from tt_smi.device_input import SmiDeviceInput, SmiDeviceTargetKind
from pyluwen import (
    PciChip,
    pci_scan,
    run_ubb_wait_for_driver_load,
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
GLX_CHIPS = 32
GLX_BDFS = [
    f"0000:{base + i:02x}:00.0" for base in BH_UBB_BUS_IDS.values() for i in range(1, 9)
]
SYSFS_PCI = "/sys/bus/pci"
PROC_TENSTORRENT = "/proc/driver/tenstorrent"
# Ethernet ports of a Blackhole Galaxy that are wired to a chip in the same box, by ASIC
# (last digit of the PCI bus). The others go to cable connectors, and one without a cable
# never comes up. From UBB_BLACKHOLE in tt-metal's tools/scaleout/board/board.cpp.
GLX_IN_BOX_PORTS = {
    1: (4, 5, 6, 7),
    2: (2, 3, 4, 5, 6, 7),
    3: (2, 3, 4, 5, 6, 7),
    4: (2, 3, 4, 5, 6, 7),
    5: (0, 1, 4, 5, 6, 7),
    6: (0, 1, 2, 3, 4, 5, 6, 7),
    7: (0, 1, 2, 3, 4, 5, 6, 7),
    8: (0, 1, 2, 3, 4, 5, 6, 7),
}
# From tt-umd's blackhole_eth.hpp (eth_status_t): its Python API cannot read these two
ETH_PORT_STATUS_ADDR = 0x7CC04  # 1 = up
ETH_HEARTBEAT_ADDR = 0x7CC70
ALL_ONES = 0xFFFFFFFF  # what a read of a dead chip returns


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


def timed_wait(seconds):
    print("\033[93mWaiting for {} seconds: 0\033[0m".format(seconds), end='')
    sys.stdout.flush()

    for i in range(1, seconds + 1):
        time.sleep(1)
        print("\r\033[93mWaiting for {} seconds: {}\033[0m".format(seconds, i), end='')
        sys.stdout.flush()
    print()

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

def umd_ubb_wait_for_driver_load():
    """
    Wait for the driver to reload for UMD, try 100 times.
    Similar to luwen's ubb_wait_for_driver_load but uses PCIDevice.enumerate_devices.
    """
    attempts = 0
    expected_chip_count = 32

    while attempts < 100:
        device_count = 0
        try:
            devices = PCIDevice.enumerate_devices()
            device_count = len(devices)
            if device_count == expected_chip_count:
                print(f"Driver loaded with {device_count} devices")
                return
        except Exception:
            pass

        print(f"Waiting for driver load ... {attempts} seconds (found {device_count} devices)")
        time.sleep(1)
        attempts += 1

    raise Exception(
        f"Driver not loaded with {expected_chip_count} devices after 100 seconds... giving up"
    )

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


def _glx_nodes() -> dict:
    """{BDF: /dev/tenstorrent index} of every chip on the bus, also of those that UMD
    hides because of TT_VISIBLE_DEVICES: the tray reset hits them all."""
    paths = glob.glob(f"{SYSFS_PCI}/drivers/tenstorrent/*/tenstorrent/tenstorrent!*")
    return {path.split("/")[-3]: int(path.rsplit("!", 1)[1]) for path in paths}


def _glx_chips(restored: bool = False) -> dict:
    """The _glx_nodes whose PCIe link is up and whose reset marker (PCI_COMMAND bit 6, set
    by USER_RESET) is cleared. With restored, only those that POST_RESET set up again
    (memory space on, bit 1): the others must not be read."""
    chips = {}
    for bdf, index in _glx_nodes().items():
        try:
            with open(f"{SYSFS_PCI}/devices/{bdf}/config", "rb") as f:
                config = f.read(6)
        except OSError:  # it dropped off the bus
            continue
        if config[:2] != b"\x52\x1e" or config[4] & 0x40:
            continue
        # udev creates the device file a moment after the sysfs entry
        if os.access(f"/dev/tenstorrent/{index}", os.R_OK | os.W_OK):
            if config[4] & 2 or not restored:
                chips[bdf] = index
    return chips


def _is_blackhole_galaxy() -> bool:
    for path in glob.glob(f"{SYSFS_PCI}/drivers/tenstorrent/*/device"):
        with open(path) as f:
            if f.read().strip() == "0xb140":
                return True
    return False


def _wait_for_glx_chips(timeout_s: int = 5) -> dict:
    """Wait until all chips are back, 1-5 s after the tray reset. Returns _glx_chips."""
    deadline = time.monotonic() + timeout_s
    while True:
        chips = _glx_chips()
        if len(chips) >= GLX_CHIPS or time.monotonic() >= deadline:
            print(f"Recount after reset: {len(chips)}/{GLX_CHIPS} chips present")
            return chips
        time.sleep(0.5)


def _write_sysfs_pci(path: str, value: str) -> None:
    """Write a file under /sys/bus/pci as root. A failure only gets a warning: the
    checks after POST_RESET name the chip that is still not right."""
    tee = subprocess.Popen(
        ["sudo", "-n", "tee", f"{SYSFS_PCI}/{path}"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        # One left behind must not hold the stderr that our caller reads to its end
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        # Not subprocess.run: it would wait for good for a write that hangs in the kernel
        tee.communicate(value, timeout=10)
    except subprocess.TimeoutExpired:
        pass
    if tee.returncode != 0:
        print(
            CMD_LINE_COLOR.YELLOW,
            f"Warning: could not write {SYSFS_PCI}/{path} (is sudo tee allowed?)",
            CMD_LINE_COLOR.ENDC,
        )


def _rescan_glx_chips(missing: List[str]) -> None:
    """Rescan the PCIe port above each chip that is off the bus. Some hosts allow sudo
    for these files only, not for /sys/bus/pci/rescan."""
    for path in glob.glob(f"{SYSFS_PCI}/devices/*/secondary_bus_number"):
        with open(path) as f:
            bus = int(f.read())
        if f"0000:{bus:02x}:00.0" in missing:
            _write_sysfs_pci(f"devices/{path.split('/')[-2]}/rescan", "1")


def _odd_iommu_types() -> tuple:
    """(IOMMU type of most chips, the chips that have another one)"""
    types = {}
    for bdf in _glx_chips():
        try:
            with open(f"{SYSFS_PCI}/devices/{bdf}/iommu_group/type") as f:
                types[bdf] = f.read().strip()
        except OSError:  # no IOMMU
            types[bdf] = ""
    usual = max(types.values(), key=list(types.values()).count, default="")
    return usual, [bdf for bdf in types if types[bdf] != usual]


def _bring_glx_chips_back() -> dict:
    """Wait for the chips after the tray reset and repair what the reset does not: a PCIe
    link that stayed down, and a chip that is off the bus. Returns _glx_chips."""
    chips = _wait_for_glx_chips()
    down = {bdf: i for bdf, i in _glx_nodes().items() if bdf not in chips}
    if down and should_use_secondary_bus_reset(True):
        print(f"Resetting the PCIe link of {len(down)} chip(s): {', '.join(down)}")
        failed = parallel_reset_device_ioctl(
            list(down.values()), IoctlResetFlags.RESET_PCIE_LINK
        )
        # The driver has already waited 10 s for a link that failed
        chips = _wait_for_glx_chips(0 if failed else 5)
    nodes = _glx_nodes()
    if len(nodes) < GLX_CHIPS:
        missing = [bdf for bdf in GLX_BDFS if bdf not in nodes]
        print(
            f"Rescanning the PCIe bus for {len(missing)} chip(s): {', '.join(missing)}"
        )
        _rescan_glx_chips(missing)
        chips = _wait_for_glx_chips()
    return chips


def _repair_iommu_types(chips: dict) -> bool:
    """A chip that a rescan added has the kernel's default IOMMU type. If the host set
    another one at boot, UMD refuses the mix. It can only change without a driver, and not
    before POST_RESET: until then the chip has no BARs and a driver cannot start on it.
    Returns whether there was such a chip."""
    usual, odd = _odd_iommu_types()
    for bdf in odd:
        try:
            with open(f"{PROC_TENSTORRENT}/{chips[bdf]}/pids") as f:
                if f.read().strip():  # a process has the chip open
                    continue
        except (KeyError, OSError):
            continue
        print(f"Changing the IOMMU type of chip {bdf} to {usual}...")
        _write_sysfs_pci("drivers/tenstorrent/unbind", bdf)
        _write_sysfs_pci(f"devices/{bdf}/iommu_group/type", usual)
        _write_sysfs_pci("drivers/tenstorrent/bind", bdf)
    if odd:
        _wait_for_glx_chips()
    return bool(odd)


def _silent_arcs(chips: dict) -> List[str]:
    """The chips whose ARC heartbeat, about 10 a second, does not move within 3 s."""

    def heartbeat(bdf):
        with open(
            f"{SYSFS_PCI}/devices/{bdf}/tenstorrent/tenstorrent!{chips[bdf]}/tt_heartbeat"
        ) as f:
            return int(f.read())

    first, dead = {}, []
    for bdf in chips:
        try:
            first[bdf] = heartbeat(bdf)
        except FileNotFoundError:
            # tt-kmd adds the file when it loads, if the ARC answers then: ask UMD instead
            try:
                TTDevice.create(chips[bdf]).init_tt_device(timedelta(seconds=3))
            except Exception:
                dead.append(bdf)
        except OSError:  # not running yet
            first[bdf] = None

    def silent(bdf):
        if first[bdf] == ALL_ONES:  # dead: another read can crash the host
            return True
        try:
            now = heartbeat(bdf)
        except OSError:
            return True
        if now == ALL_ONES:
            first[bdf] = now
        return now == first[bdf]

    waiting = list(first)
    deadline = time.monotonic() + 3
    while waiting and time.monotonic() < deadline:
        time.sleep(0.1)
        waiting = [bdf for bdf in waiting if silent(bdf)]
    return dead + waiting


def _glx_link_faults(chips: dict) -> dict:
    """{BDF: fault} of a chip that did not start, or else of those with an Ethernet port to
    a chip in this box that is not up after 15 s. The port's heartbeat must move too: its
    firmware can stand still while the status says up."""
    print("Waiting for the Ethernet links inside the box...")
    waiting = {bdf: list(GLX_IN_BOX_PORTS.get(int(bdf[6], 16), ())) for bdf in chips}
    devices, beats = {}, {}
    deadline = time.monotonic() + 15
    while True:
        for bdf, ports in waiting.items():
            try:
                if bdf not in devices:
                    devices[bdf] = TTDevice.create(chips[bdf])
                    # Fails if the chip's own start-up did, such as its memory training
                    devices[bdf].init_tt_device(timedelta(seconds=5))
                for port in list(ports):
                    # Translated NOC coordinates of the port
                    status, beat = (
                        devices[bdf].noc_read32(20 + port, 25, addr)
                        for addr in (ETH_PORT_STATUS_ADDR, ETH_HEARTBEAT_ADDR)
                    )
                    if ALL_ONES in (status, beat):
                        return {bdf: "stopped answering"}
                    if beats.setdefault((bdf, port), beat) != beat and status == 1:
                        ports.remove(port)
            except Exception as e:  # from UMD; do not read this chip again
                reason = str(e).split("\n")[0]  # the rest is a stack trace
                return {bdf: f"cannot be used ({reason})"}
        down = {bdf: ports for bdf, ports in waiting.items() if ports}
        if not down or time.monotonic() >= deadline:
            return {b: f"has Ethernet port(s) {p} down" for b, p in down.items()}
        time.sleep(0.2)


def _warn_of_slow_pcie(chips: dict) -> None:
    """A slow PCIe link is no failure: the chip works. Some Galaxies run at 16 GT/s on
    purpose, none slower. The port above the chip knows how many lanes it should have.
    """
    for bdf in chips:
        port = os.path.dirname(os.path.realpath(f"{SYSFS_PCI}/devices/{bdf}"))
        try:
            speed, width, lanes = (
                float(open(f"{port}/{name}").read().split()[0])
                for name in (
                    "current_link_speed",
                    "current_link_width",
                    "max_link_width",
                )
            )
        except (OSError, ValueError):  # no port above the chip, or "Unknown"
            continue
        if speed < 16 or width < lanes:
            print(
                CMD_LINE_COLOR.YELLOW,
                f"Warning: chip {bdf} has a slow PCIe link ({speed} GT/s x{width:.0f}) after reset.",
                CMD_LINE_COLOR.ENDC,
            )


def _glx_faults() -> dict:
    """{BDF: fault} of a Blackhole Galaxy's chips after POST_RESET."""
    chips = _glx_chips(restored=True)
    silent = _silent_arcs(chips)
    if silent and should_use_secondary_bus_reset(True):
        # POST_RESET can come before a chip's ARC runs, and tt-kmd then leaves the chip
        # half set up
        print(f"Resetting {len(silent)} chip(s) with a silent ARC: {', '.join(silent)}")
        for flag in (
            IoctlResetFlags.USER_RESET,
            IoctlResetFlags.RESET_PCIE_LINK,
            IoctlResetFlags.POST_RESET,
        ):
            parallel_reset_device_ioctl([chips[bdf] for bdf in silent], flag)
        chips = _glx_chips(restored=True)
        silent = _silent_arcs(chips)
    if not silent and _repair_iommu_types(chips):
        chips = _glx_chips(restored=True)
        silent = _silent_arcs(chips)
    faults = dict.fromkeys(silent, "has an ARC that does not answer")
    if len(chips) < GLX_CHIPS:
        for bdf in set(GLX_BDFS) - set(chips):
            faults[bdf] = "did not come back"
    usual, odd = _odd_iommu_types()
    for bdf in odd:
        faults.setdefault(bdf, f"has another IOMMU type than the others ({usual})")
    if not faults:
        faults = _glx_link_faults(chips)
        _warn_of_slow_pcie(chips)
    return faults


def glx_6u_trays_reset(
    reinit: bool = True,
    ubb_num: str = "0xF",
    dev_num: str = "0xFF",
    op_mode: str = GLX_IPMI_OP_MODE_NO_RETIMER,
    reset_time: str = "0xF",
    print_status: bool = True,
    use_umd: bool = False,
    tries: int = 3,
):
    """
    Reset the ASICs on the galaxy systems with the following steps:
    1. Perform USER_RESET ioctl on all chips
    2. Reset the trays with IPMI (op_mode 0x3, no PCIe retimer)
    3. Wait until all chips are back (Wormhole: wait for 30s first)
    4. Perform POST_RESET ioctl on all chips
    5. Blackhole: check the chips, and start again if one has a fault
    6. Reinit all chips

    Args:
        reinit: Whether to reinitialize the chips after reset.
        ubb_num: The UBB number to reset. 0x0~0xF (bit map)
        dev_num: The device number to reset. 0x0~0xFF(bit map)
        op_mode: IPMI operation mode. 0x3 = reset without PCIe retimer (BMC v0.05.22+).
        reset_time: The reset time to use. resolution 10ms (ex. 0xF => 15 => 150ms)
        print_status: Whether to print out animations while detecting chips.
        use_umd: Whether to enumerate/reinit with UMD or pyluwen.
        tries: How often to reset a Blackhole Galaxy at most.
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

    blackhole = _is_blackhole_galaxy()
    if blackhole:
        device_ids = list(_glx_nodes().values())
    elif use_umd:
        device_ids = list(PCIDevice.enumerate_devices())
    else:
        device_ids = pci_scan()

    if should_use_secondary_bus_reset(True):
        print(
            CMD_LINE_COLOR.BLUE,
            f"Issuing RESET_PCIE_LINK on {len(device_ids)} devices before IPMI reset...",
            CMD_LINE_COLOR.ENDC,
        )
        # Not for a chip that is down already: the driver would wait 10 s for its link
        for interface_id in parallel_reset_device_ioctl(
            list(_glx_chips().values()) if blackhole else device_ids,
            IoctlResetFlags.RESET_PCIE_LINK,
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
    run_galaxy_ipmi_reset(ubb_num, dev_num, op_mode, reset_time)
    if not blackhole:
        timed_wait(30)
        # This function waits for all 32 chips to reappear on the bus.
        run_ubb_wait_for_driver_load()

    # Issue POST_RESET ioctl on all devices after they reappear
    if blackhole:
        post_reset_ids = list(_bring_glx_chips_back().values())
    elif use_umd:
        post_reset_ids = list(PCIDevice.enumerate_devices())
    else:
        post_reset_ids = pci_scan()
    print(
        CMD_LINE_COLOR.BLUE,
        f"Issuing POST_RESET on {len(post_reset_ids)} devices after IPMI reset...",
        CMD_LINE_COLOR.ENDC,
    )
    post_reset_failed = parallel_reset_device_ioctl(
        post_reset_ids, IoctlResetFlags.POST_RESET
    )
    for interface_id in post_reset_failed:
        print(
            CMD_LINE_COLOR.RED,
            f"Error: POST_RESET failed for device /dev/tenstorrent/{interface_id}.",
            CMD_LINE_COLOR.ENDC,
        )
    faults = _glx_faults() if blackhole else {}
    for bdf, fault in sorted(faults.items()):
        tray_bus = int(bdf.split(":")[1], 16) & 0xF0
        tray = next((t for t, bus in BH_UBB_BUS_IDS.items() if bus == tray_bus), "?")
        print(
            CMD_LINE_COLOR.RED,
            f"Error: chip {bdf} (tray {tray}) {fault} after reset.",
            CMD_LINE_COLOR.ENDC,
        )
    if blackhole and (faults or post_reset_failed) and tries > 1:
        print(CMD_LINE_COLOR.YELLOW, "Resetting again...", CMD_LINE_COLOR.ENDC)
        return glx_6u_trays_reset(
            reinit, print_status=print_status, use_umd=use_umd, tries=tries - 1
        )
    if faults or post_reset_failed:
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

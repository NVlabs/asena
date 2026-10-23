<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# gs_usb.c provenance

This file records the provenance of `gs_usb.c`. `gs_usb.c` is an unmodified
copy of `drivers/net/can/usb/gs_usb.c` from NVIDIA's L4T R38.2.1 kernel
(JetPack 7, kernel 6.8.12-tegra). The source is the OE4T mirror:

    https://raw.githubusercontent.com/OE4T/linux-noble-nvidia-tegra/l4t/l4t-r38.2.1-Ubuntu-nvidia-tegra-pvw-6.8.0-1009.9/drivers/net/can/usb/gs_usb.c
    sha256 81065ac614f535f69946cd4889285fcb665a899626ef0db5aca3b6d1c11d35b3

The Thor's kernel has `CONFIG_CAN_GS_USB` unset. So the CANable gripper
dongles (1d50:606f, candleLight) have no driver. `../install_grippers.sh`
builds this copy out of tree against the headers of the kernel in use. The copy differs from upstream v6.8.12 by NVIDIA backports
(runtime endpoint detection, extra device IDs). So it is the exact match for
this kernel. The license is GPL-2.0-only, as the SPDX header says.

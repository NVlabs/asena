# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

CC ?= cc
CFLAGS ?= -O2 -Wall -Wextra -fstack-protector-strong -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=2
SRC := asena_agent_exec.c
SRC_SHA := $(shell (sha256sum $(SRC) 2>/dev/null || shasum -a 256 $(SRC)) | cut -c1-64)

agent-exec: $(SRC)
	@test -n "$(SRC_SHA)" || { echo "cannot hash $(SRC)" >&2; exit 1; }
	$(CC) $(CFLAGS) -DSRC_SHA='"$(SRC_SHA)"' -o $@ $(SRC)

clean:
	rm -f agent-exec

.PHONY: clean

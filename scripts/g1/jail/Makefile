# agent-exec: the seccomp exec wrapper between sudo and the jailed agent's bash.
# scripts/g1/thor_agent_jail.sh copies this directory's source and Makefile into a temporary
# directory, builds there as root and installs the result root:root 0755. The source's sha256 is
# compiled in; `agent-exec --describe` prints it and the coding agent's harness preflight
# (scripts/coding_agent/harness.py) compares it with the repo.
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

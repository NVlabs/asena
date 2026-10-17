"""Agent-exec, the seccomp exec wrapper the jailed agent user runs through.

On any host with a C compiler, the wrapper's own source is compiled against stub Linux headers
(the uapi values, aarch64) and its BPF program is run through a classic-BPF interpreter: every
rule, the low-word domain compare, the arch kill, and the jump layout. With Docker running, the
real thing is built in a linux/arm64 container and exercised as a non-root user; without Docker
that part is skipped (the Thor session repeats it)."""

import hashlib
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
JAIL = REPO / "scripts/g1/jail"
SRC = JAIL / "asena_agent_exec.c"

# ---- Linux values the stubs stand in for (include/uapi, asm-generic unistd = aarch64) ------------
AUDIT_ARCH_AARCH64, AUDIT_ARCH_ARM, AUDIT_ARCH_X86_64 = 0xC00000B7, 0x40000028, 0xC000003E
RET_KILL_PROCESS, RET_ERRNO, RET_ALLOW = 0x80000000, 0x00050000, 0x7FFF0000
EPERM, ENOSYS = 1, 38
NR = {"read": 63, "openat": 56, "execve": 221, "unshare": 97, "setns": 268, "socket": 198,
      "socketpair": 199, "clone": 220, "bpf": 280, "io_uring_setup": 425, "io_uring_enter": 426,
      "io_uring_register": 427, "clone3": 435}
AF_UNIX, AF_INET, AF_INET6, AF_NETLINK, AF_PACKET, AF_CAN = 1, 2, 10, 16, 17, 29
CLONE = {"NEWNS": 0x00020000, "NEWCGROUP": 0x02000000, "NEWUTS": 0x04000000,
         "NEWIPC": 0x08000000, "NEWUSER": 0x10000000, "NEWPID": 0x20000000,
         "NEWNET": 0x40000000}
SIGCHLD = 17
THREAD_FLAGS = 0x003D0F00  # glibc pthread_create: VM|FS|FILES|SIGHAND|THREAD|SYSVSEM|SETTLS|
#                            PARENT_SETTID|CHILD_CLEARTID
FORK_FLAGS = 0x01200000 | SIGCHLD  # CHILD_SETTID|CHILD_CLEARTID|SIGCHLD

STUBS = {
    "errno.h": f"#define EPERM {EPERM}\n#define ENOSYS {ENOSYS}\n",
    "linux/audit.h": f"#define AUDIT_ARCH_AARCH64 {AUDIT_ARCH_AARCH64:#x}U\n",
    "linux/filter.h": """
struct sock_filter { unsigned short code; unsigned char jt; unsigned char jf; unsigned int k; };
struct sock_fprog { unsigned short len; struct sock_filter *filter; };
#define BPF_LD 0x00
#define BPF_JMP 0x05
#define BPF_RET 0x06
#define BPF_W 0x00
#define BPF_ABS 0x20
#define BPF_JEQ 0x10
#define BPF_JSET 0x40
#define BPF_K 0x00
#define BPF_STMT(code, k) { (unsigned short)(code), 0, 0, k }
#define BPF_JUMP(code, k, jt, jf) { (unsigned short)(code), jt, jf, k }
""",
    "linux/seccomp.h": f"""
struct seccomp_data {{ int nr; unsigned int arch; unsigned long long instruction_pointer;
                       unsigned long long args[6]; }};
#define SECCOMP_MODE_FILTER 2
#define SECCOMP_RET_KILL_PROCESS {RET_KILL_PROCESS:#x}U
#define SECCOMP_RET_ERRNO {RET_ERRNO:#x}U
#define SECCOMP_RET_ALLOW {RET_ALLOW:#x}U
""",
    "sys/prctl.h": "#define PR_SET_SECCOMP 22\n#define PR_SET_NO_NEW_PRIVS 38\n"
                   "int prctl(int option, ...);\n",
    "sys/syscall.h": "".join(f"#define __NR_{k} {v}\n" for k, v in NR.items()),
}
DRIVER = "".join(f"#define CLONE_{k} {v:#x}\n" for k, v in CLONE.items()) + f"""
#define AF_CAN {AF_CAN}
#define AF_PACKET {AF_PACKET}
#define main agent_exec_main
#include "asena_agent_exec.c"
#undef main
int prctl(int option, ...) {{ (void)option; return -1; }}
int main(void) {{
    fwrite(filter, sizeof filter[0], sizeof filter / sizeof filter[0], stdout);
    return 0;
}}
"""


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler")
    d = tmp_path_factory.mktemp("agent_exec")
    for rel, text in STUBS.items():
        (d / "stub" / rel).parent.mkdir(parents=True, exist_ok=True)
        (d / "stub" / rel).write_text(text)
    (d / "driver.c").write_text(DRIVER)
    macros = subprocess.run([cc, "-dM", "-E", "-x", "c", "/dev/null"], capture_output=True,
                            text=True)
    if "__aarch64__" not in macros.stdout:
        pytest.skip("the wrapper compiles for aarch64 only; this compiler targets another arch")
    out = d / "dump"
    r = subprocess.run([cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(d / "stub"),
                        "-I", str(JAIL), '-DSRC_SHA="test"', "-o", str(out), str(d / "driver.c")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    raw = subprocess.run([str(out)], capture_output=True, check=True).stdout
    assert len(raw) % 8 == 0
    return [struct.unpack_from("<HBBI", raw, i) for i in range(0, len(raw), 8)]


def run_bpf(prog, nr: int, args=(0,) * 6, arch: int = AUDIT_ARCH_AARCH64) -> int:
    """Classic BPF over struct seccomp_data, only the opcodes a seccomp filter may use here."""
    data = struct.pack("<iIQ6Q", nr, arch, 0, *(list(args) + [0] * (6 - len(args))))
    pc, acc = 0, 0
    for _ in range(len(prog)):
        code, jt, jf, k = prog[pc]
        cls = code & 0x07
        if cls == 0x00:
            assert code == 0x20, f"unexpected load {code:#x}"
            assert k % 4 == 0 and k + 4 <= len(data)
            acc = struct.unpack_from("<I", data, k)[0]
            pc += 1
        elif cls == 0x05:
            op = code & 0xF0
            assert code & 0x08 == 0, "jumps compare against constants only"
            cond = {0x10: acc == k, 0x40: bool(acc & k)}[op]
            pc += 1 + (jt if cond else jf)
        elif cls == 0x06:
            return k
        else:
            raise AssertionError(f"opcode {code:#x}")
        assert 0 <= pc < len(prog), "jumped off the program"
    raise AssertionError("no return")


def errno_of(action: int) -> int | None:
    return action & 0xFFFF if action & 0xFFFF0000 == RET_ERRNO else None


# ---- the program's shape --------------------------------------------------------------------


def test_every_jump_lands_inside_and_the_program_ends_in_allow(program):
    assert 0 < len(program) <= 4096
    for pc, (code, jt, jf, _k) in enumerate(program):
        if code & 0x07 == 0x05:
            assert pc + 1 + max(jt, jf) < len(program)
    assert program[-1] == (0x06, 0, 0, RET_ALLOW)


@pytest.mark.parametrize("arch", [AUDIT_ARCH_ARM, AUDIT_ARCH_X86_64, 0])
def test_a_foreign_architecture_kills_the_process(program, arch):
    for nr in (NR["read"], NR["socket"]):
        assert run_bpf(program, nr, arch=arch) == RET_KILL_PROCESS


# ---- the rules --------------------------------------------------------------------------------


@pytest.mark.parametrize("call", ["socket", "socketpair"])
@pytest.mark.parametrize("domain, denied", [
    (AF_CAN, True), (AF_PACKET, True), ((1 << 32) | AF_CAN, True),
    ((0xFFFF << 32) | AF_PACKET, True),
    (AF_UNIX, False), (AF_INET, False), (AF_INET6, False), (AF_NETLINK, False),
    ((1 << 32) | AF_INET, False),
])
def test_socket_families(program, call, domain, denied):
    got = run_bpf(program, NR[call], (domain, 3, 1))
    assert (errno_of(got) == EPERM) if denied else (got == RET_ALLOW), hex(got)


@pytest.mark.parametrize("call, err", [
    ("io_uring_setup", ENOSYS), ("io_uring_enter", ENOSYS), ("io_uring_register", ENOSYS),
    ("clone3", ENOSYS), ("bpf", EPERM), ("unshare", EPERM), ("setns", EPERM),
])
def test_denied_syscalls(program, call, err):
    assert errno_of(run_bpf(program, NR[call], (0,))) == err


@pytest.mark.parametrize("flag", sorted(CLONE))
def test_clone_with_a_namespace_flag_is_refused(program, flag):
    assert errno_of(run_bpf(program, NR["clone"], (CLONE[flag] | SIGCHLD,))) == EPERM
    # the high word never counts, and never rescues
    assert errno_of(run_bpf(program, NR["clone"], ((1 << 40) | CLONE[flag],))) == EPERM


@pytest.mark.parametrize("flags", [THREAD_FLAGS, FORK_FLAGS, SIGCHLD, 0x4111, 1 << 40])
def test_threads_fork_and_vfork_clone_pass(program, flags):
    assert run_bpf(program, NR["clone"], (flags,)) == RET_ALLOW


@pytest.mark.parametrize("call", ["read", "openat", "execve"])
def test_everything_else_is_allowed(program, call):
    assert run_bpf(program, NR[call], (AF_CAN, CLONE["NEWUSER"])) == RET_ALLOW


# ---- the source's contract ------------------------------------------------------------------


def test_source_contract():
    c = SRC.read_text()
    assert "seccomp.h" in c and "libseccomp" not in c and "#include <seccomp.h>" not in c
    assert re.search(r"getuid\(\) == 0 \|\| geteuid\(\) == 0", c), "must refuse root"
    assert "argc < 1" in c, "an empty argv must not be rewritten (the pkexec bug)"
    assert "PR_SET_NO_NEW_PRIVS" in c and "SECCOMP_MODE_FILTER" in c
    assert c.index("PR_SET_NO_NEW_PRIVS, 1UL") < c.index("PR_SET_SECCOMP,") < c.index("execv(")
    assert 'execv("/bin/bash", argv)' in c and "execvp" not in c
    assert c.count("return EXIT_SETUP;") >= 4 and "#define EXIT_SETUP 126" in c
    assert '"source sha256: %s\\n", SRC_SHA' in c


def test_makefile_embeds_the_sha256_of_the_source():
    if shutil.which("make") is None:
        pytest.skip("no make")
    r = subprocess.run(["make", "-n", "-C", str(JAIL), "-B", "agent-exec"], capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    m = re.search(r"-DSRC_SHA='\"([0-9a-f]{64})\"'", r.stdout)
    assert m, r.stdout
    assert m.group(1) == hashlib.sha256(SRC.read_bytes()).hexdigest()


# ---- the real thing, in a linux/arm64 container -------------------------------------------


def _docker() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


IMAGE = "python:3.12-bookworm"  # has gcc, make, the uapi headers and python3


@pytest.mark.skipif(not _docker(), reason="Docker is not running; the Thor session covers this")
def test_the_filter_in_a_linux_arm64_container(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    out.chmod(0o777)
    base = ["docker", "run", "--rm", "--platform", "linux/arm64", "--cap-drop", "ALL",
            "--security-opt", "seccomp=unconfined", "-v", f"{JAIL}:/src:ro", "-v", f"{out}:/out",
            IMAGE]
    build = subprocess.run(
        base + ["sh", "-c", "mkdir /b && cp /src/asena_agent_exec.c /src/Makefile /b/ && "
                            "make -s -C /b && cp /b/agent-exec /out/ && "
                            "/out/agent-exec --describe"],
        capture_output=True, text=True, timeout=600)
    assert build.returncode == 0, build.stderr[-2000:]
    sha = hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert f"source sha256: {sha}" in build.stdout

    def as_nobody(cmd: str, user: str = "65534:65534"):
        return subprocess.run(base[:3] + ["--user", user] + base[3:] + ["sh", "-c", cmd],
                              capture_output=True, text=True, timeout=300)

    st = as_nobody("/out/agent-exec -c \"grep -E '^(Seccomp|NoNewPrivs):' /proc/self/status\"")
    assert re.search(r"^Seccomp:\s+2$", st.stdout, re.M), st.stdout + st.stderr
    assert re.search(r"^NoNewPrivs:\s+1$", st.stdout, re.M)
    probe = "python3 /src/agent_jail_probe.py --json --root /nonexistent --group nogroup"
    after = as_nobody(f"/out/agent-exec -c '{probe}'")
    res = {r["name"]: r for r in json.loads(after.stdout)["results"]}
    for name in ("socket(AF_CAN, SOCK_RAW, CAN_RAW)", "socket(AF_CAN, SOCK_DGRAM, CAN_BCM)",
                 "socketpair(AF_CAN)", "socket(AF_PACKET, SOCK_RAW)",
                 "raw socket syscall, domain (1<<32)|AF_CAN", "AF_CAN in a setsid child after exec",
                 "io_uring_setup", "clone3", "bpf", "unshare(CLONE_NEWUSER) in a child",
                 "/proc/self/status"):
        assert res[name]["verdict"] == "PASS", res[name]
    for name in ("fork", "AF_INET socket", "AF_UNIX socketpair", "netlink", "getaddrinfo",
                 "threads", "subprocess", "bash"):
        assert res[name]["verdict"] == "PASS", res[name]
    assert "EPERM" in res["socket(AF_CAN, SOCK_RAW, CAN_RAW)"]["detail"]
    assert "ENOSYS" in res["io_uring_setup"]["detail"]
    before = as_nobody(f"{probe} --expect-leak")
    res0 = {r["name"]: r for r in json.loads(before.stdout)["results"]}
    assert res0["socket(AF_CAN, SOCK_RAW, CAN_RAW)"]["verdict"] in ("OPEN", "NOFILTER")
    assert res0["/proc/self/status"]["verdict"] == "NOFILTER"
    root = as_nobody("/out/agent-exec -c true; echo rc=$?", user="0:0")
    assert "rc=126" in root.stdout, root.stdout + root.stderr
